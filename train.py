"""Spoken grammar scoring (1-5) from audio + transcript.

Single-file training script: data pipeline, model, optimizer/scheduler, training loop.
CPU-compatible (GPU used automatically if available unless --device cpu).

Architecture (see README for design notes):
  audio  : frozen wav2vec 2.0 -> softmax layer-weighted sum -> Linear(d) -> 1 TransformerEncoderLayer(4 heads,
           key padding mask) -> masked attention pooling -> a          (frame sequence kept)
  text   : frozen BERT -> softmax layer-weighted sum -> Linear(d) -> packed BiGRU -> [masked mean ; masked max]
           -> Linear(d) -> t                                                 (token sequence kept)
  cross  : MHA(q=text tokens, k=v=audio frames, audio key padding mask) + residual + LayerNorm -> masked mean -> c
  fusion : softmax over 3 sources, per dimension, gate logits from [a;t;c] -> weighted sum
  head   : MLP -> z ;  score = 1 + 4 * sigmoid(z)   (always strictly inside (1, 5))
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import wave
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

SAMPLE_RATE = 16000
SCORE_MIN, SCORE_MAX = 1.0, 5.0


# ----------------------------------------------------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """worker_init_fn: derive numpy/random seeds from torch's per-worker seed.

    torch gives every worker a distinct seed (base_seed + worker_id, base_seed drawn from the DataLoader generator),
    so workers never share streams and a fixed --seed reproduces them. Our augmentation does not even rely on this
    (it uses an explicit per-(seed, epoch, index) RNG, see GrammarDataset), this is belt-and-braces for any other
    library that touches the global RNGs.
    """
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    xm, ym = x - x.mean(), y - y.mean()
    denom = math.sqrt(float((xm * xm).sum()) * float((ym * ym).sum()))
    return float((xm * ym).sum() / denom) if denom > 0 else float("nan")  # undefined for constant predictions


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.sqrt(np.mean((x - y) ** 2)))


def _read_pcm_wav_16k(path: str | Path, max_samples: int | None) -> np.ndarray | None:
    """Fast path: 16 kHz PCM RIFF wav via stdlib; only the first max_samples frames are read. None if not applicable."""
    try:
        with wave.open(str(path), "rb") as w:
            sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            if sr != SAMPLE_RATE or sw not in (2, 4):
                return None
            raw = w.readframes(min(n, max_samples) if max_samples else n)
    except (wave.Error, EOFError):
        return None
    x = np.frombuffer(raw, dtype="<i2" if sw == 2 else "<i4").astype(np.float32) / (32768.0 if sw == 2 else 2.0**31)
    return x.reshape(-1, ch).mean(axis=1) if ch > 1 else x


def _read_any_av(path: str | Path, max_samples: int | None) -> np.ndarray:
    """Everything else (other sample rates, stereo, AAC/MP4 files named .wav): decode with PyAV (bundled FFmpeg) and
    resample to 16 kHz mono float with libswresample (proper anti-aliasing, unlike linear interpolation). Decoding stops
    as soon as max_samples output samples exist, so truncation also happens at read time."""
    import av

    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    chunks, got = [], 0
    with av.open(str(path)) as c:
        for frame in c.decode(audio=0):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1))
                got += chunks[-1].size
            if max_samples and got >= max_samples:
                break
        else:
            for f in resampler.resample(None):  # flush
                chunks.append(f.to_ndarray().reshape(-1))
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def read_wav(path: str | Path, max_samples: int | None = None) -> np.ndarray:
    """Read audio lazily from disk, truncated to the first `max_samples` samples; mono float32 at 16 kHz.

    NOTE: the provided dataset is NOT uniformly 16 kHz mono wav (verified: 8/16/22.05/44.1/48 kHz, some stereo, and 25
    files are AAC-in-MP4 with a .wav extension), hence the PyAV fallback.
    """
    x = _read_pcm_wav_16k(path, max_samples)
    if x is None:
        x = _read_any_av(path, max_samples)
    if max_samples is not None:
        x = x[:max_samples]
    if not np.isfinite(x).all():  # corrupted decode: never let NaN/inf reach the model
        print(f"[warn] {path}: non-finite samples replaced by 0")
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(x, dtype=np.float32)


# ----------------------------------------------------------------------------------------------------------------------
# Metadata
# ----------------------------------------------------------------------------------------------------------------------
ID_CANDS = ["sample_id", "id", "utt_id", "uid", "filename", "file_name", "file", "audio", "audio_path", "path", "wav"]
AUDIO_CANDS = ["audio_path", "wav_path", "path", "filepath", "file_path", "filename", "file_name", "file", "audio", "wav"]
SCORE_CANDS = ["grammar_score", "score", "grammar", "label", "target", "rating"]
TEXT_CANDS = ["transcript", "transcription", "text", "sentence", "asr", "asr_text"]


def _pick(cols, cands, user=None, required=True, what=""):
    if user:
        if user not in cols:
            raise KeyError(f"--{what}_col '{user}' not in columns {list(cols)}")
        return user
    lower = {c.lower(): c for c in cols}
    for c in cands:
        if c in lower:
            return lower[c]
    if required:
        raise KeyError(f"could not auto-detect the {what} column in {list(cols)}; pass --{what}_col")
    return None


def find_metadata(data_dir: Path) -> Path:
    for pat in ("*.csv", "*.tsv", "*.jsonl", "*.json"):
        found = sorted(data_dir.glob(pat)) or sorted(data_dir.rglob(pat))
        found = [f for f in found if "preds" not in f.name.lower() and "transcripts_asr" not in f.name.lower()]
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            raise FileNotFoundError(f"several metadata files found {found}; pass --metadata")
    raise FileNotFoundError(f"no metadata file (csv/tsv/json/jsonl) under {data_dir}; pass --metadata")


def _read_table(p: Path) -> pd.DataFrame:
    if p.suffix == ".tsv":
        return pd.read_csv(p, sep="\t")
    if p.suffix == ".jsonl":
        return pd.read_json(p, lines=True)
    if p.suffix == ".json":
        return pd.read_json(p)
    return pd.read_csv(p)


def load_metadata(args) -> pd.DataFrame:
    """Return a DataFrame with columns: sample_id, audio_path, score, text, split, orig_idx (row order in the file)."""
    data_dir = Path(args.data_dir)
    meta_path = Path(args.metadata) if args.metadata else find_metadata(data_dir)
    df = _read_table(meta_path)
    cols = list(df.columns)
    id_col = _pick(cols, ID_CANDS, args.id_col, what="id")
    audio_col = _pick(cols, AUDIO_CANDS, args.audio_col, required=False, what="audio")
    score_col = _pick(cols, SCORE_CANDS, args.score_col, required=False, what="score")
    text_col = _pick(cols, TEXT_CANDS, args.text_col, required=False, what="text")
    split_col = args.split_col if args.split_col and args.split_col in cols else ("split" if "split" in cols else None)

    audio_root = Path(args.audio_dir) if args.audio_dir else meta_path.parent
    wav_index = None

    def resolve(row) -> str:
        nonlocal wav_index
        ref = str(row[audio_col]) if audio_col else str(row[id_col])
        for cand in (Path(ref), audio_root / ref, audio_root / f"{ref}.wav", data_dir / ref, data_dir / f"{ref}.wav"):
            if cand.is_file():
                return str(cand)
        if wav_index is None:  # fall back to a recursive search by file stem; refuse ambiguous matches
            wav_index = {}
            for f in data_dir.rglob("*.wav"):
                wav_index.setdefault(f.stem, []).append(str(f))
        hits = wav_index.get(Path(ref).stem, [])
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise FileNotFoundError(f"'{ref}' is ambiguous {hits}; pass --audio_dir")
        raise FileNotFoundError(f"wav for '{ref}' not found under {audio_root} or {data_dir}")

    out = pd.DataFrame({
        "sample_id": df[id_col].astype(str).map(lambda s: Path(s).stem if s.lower().endswith(".wav") else s),
        "audio_path": df.apply(resolve, axis=1),
        "score": df[score_col].astype(float) if score_col else np.nan,
        "text": df[text_col].fillna("").astype(str) if text_col else None,
        "split": df[split_col].astype(str).str.lower() if split_col else None,
        "orig_idx": np.arange(len(df)),
    })
    print(f"[data] metadata={meta_path} rows={len(out)} id_col={id_col} audio_col={audio_col} score_col={score_col} "
          f"text_col={text_col} split_col={split_col}")
    if text_col is None:
        out["text"] = transcribe_missing(out, args)
    if score_col is not None and out["score"].isna().any():
        raise ValueError("some rows have no score")
    if score_col is None:
        print("[data] no score column: unlabeled set (inference only, metrics skipped)")
    return out


def transcribe_missing(df: pd.DataFrame, args) -> list[str]:
    """The provided dataset has NO transcripts, so we run Whisper ASR once and cache per clip in
    <asr_cache> (key = audio path + model + max_audio_sec, so train/test and different truncations never collide).

    The ASR input is the same first --max_audio_sec seconds the audio stream sees, so the text tokens and audio frames
    in cross-attention cover the same speech. ASR runs on the clean (un-augmented) audio.
    Caveat (README): Whisper's language model tends to smooth over disfluencies and some grammar errors, which biases
    the text stream towards "more grammatical" transcripts.
    """
    cache = Path(args.asr_cache)
    key = lambda p: f"{Path(p).parent.name}/{Path(p).name}|{args.asr_model}|{args.max_audio_sec}"  # noqa: E731

    def norm_key(k: str) -> str:  # accept legacy absolute-path keys -> "<folder>/<file>|model|sec" (no local paths)
        path, *rest = k.split("|")
        p = Path(path.replace("\\", "/"))
        return "|".join([f"{p.parent.name}/{p.name}", *rest])

    m = {}
    if cache.is_file():
        c = pd.read_csv(cache, dtype=str, keep_default_na=False)
        m = {norm_key(k): t for k, t in zip(c.key, c.text)}
        if list(m) != list(c.key):  # rewrite once in the portable format
            pd.DataFrame({"key": list(m), "text": list(m.values())}).to_csv(cache, index=False)
    todo = [p for p in df.audio_path if key(p) not in m]
    print(f"[asr] no transcript column -> Whisper ({args.asr_model}); cached {len(df) - len(todo)}, "
          f"to transcribe {len(todo)}")
    if todo:
        from transformers import pipeline

        asr = pipeline("automatic-speech-recognition", model=args.asr_model, device="cpu", chunk_length_s=30)
        for i, p in enumerate(todo):
            x = read_wav(p, int(args.max_audio_sec * SAMPLE_RATE))
            m[key(p)] = asr({"raw": x, "sampling_rate": SAMPLE_RATE},
                            generate_kwargs={"language": "en", "task": "transcribe"})["text"].strip()
            print(f"  [{i + 1}/{len(todo)}] {Path(p).name}: {m[key(p)][:90]}", flush=True)
            cache.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"key": list(m), "text": list(m.values())}).to_csv(cache, index=False)  # save as we go
    texts = [m[key(p)] for p in df.audio_path]
    # sanity: conversational speech is ~2-3 words/s; far fewer means Whisper dropped/hallucinated content
    for sid, p, t in zip(df.sample_id, df.audio_path, texts):
        n_words = len(t.split())
        if n_words == 0:
            print(f"[asr][warn] {sid}: EMPTY transcript (BERT still sees [CLS][SEP]; text stream carries no content)")
        elif n_words < 0.25 * args.max_audio_sec:  # < 0.25 words/s over the analysed window
            print(f"[asr][warn] {sid}: only {n_words} words for up to {args.max_audio_sec:.0f}s of audio: '{t[:60]}'")
    return texts


def make_split(df: pd.DataFrame, val_frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use the metadata split column if present, else a seeded split stratified by integer score."""
    if df["split"].notna().all():
        tr = df[df.split.isin(["train", "training"])]
        va = df[df.split.isin(["val", "valid", "validation", "dev"])]
        if len(tr) and len(va):
            return tr.reset_index(drop=True), va.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    val_idx = []
    for _, g in df.groupby(df.score):  # labels are half-steps (1.0, 1.5, ... 5.0): stratify on the exact value
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        val_idx.extend(idx[: int(round(len(idx) * val_frac))])
    va_mask = df.index.isin(val_idx)
    tr, va = df[~va_mask].reset_index(drop=True), df[va_mask].reset_index(drop=True)
    # rare classes (1 sample) round to 0 val items and stay in train; make sure Pearson is even defined
    if len(va) < 2 or va.score.nunique() < 2 or len(tr) < 2:
        raise ValueError(f"degenerate split: train={len(tr)} val={len(va)} (val classes {va.score.nunique()}); "
                         f"increase --val_frac or provide a split column")
    if set(tr.sample_id) & set(va.sample_id):
        raise ValueError("sample_id overlap between train and val")
    return tr, va


# ----------------------------------------------------------------------------------------------------------------------
# Dataset / collate
# ----------------------------------------------------------------------------------------------------------------------
class GrammarDataset(Dataset):
    """Reads each wav from disk in __getitem__ -> truncate to max_audio_sec -> (train only) augment -> preprocess.

    Augmentation randomness comes from np.random.default_rng([seed, epoch, index]):
      * every sample/epoch gets its own independent stream, so two DataLoader workers can never repeat each other's
        draws (they process different indices, and the stream does not depend on worker state at all);
      * the result is fully reproducible for a fixed --seed and is even identical for num_workers=0 vs 2.
    Call `set_epoch(e)` before each epoch (workers are re-created each epoch since persistent_workers=False, so they
    pick up the new epoch).
    """

    def __init__(self, df: pd.DataFrame, max_audio_sec: float, train: bool, seed: int = 0, normalize: bool = True,
                 gain_db: float = 6.0, snr_db: tuple[float, float] = (15.0, 30.0)):
        self.df = df.reset_index(drop=True)
        self.max_samples = int(round(max_audio_sec * SAMPLE_RATE))
        self.train = train
        self.seed = seed
        self.normalize = normalize
        self.gain_db = gain_db
        self.snr_db = snr_db
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.df)

    def augment(self, x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
        g_db = rng.uniform(-self.gain_db, self.gain_db)
        x = x * np.float32(10.0 ** (g_db / 20.0))
        snr = rng.uniform(*self.snr_db)
        p_sig = float(np.mean(x.astype(np.float64) ** 2))
        if p_sig > 0:
            noise_std = math.sqrt(p_sig / (10.0 ** (snr / 10.0)))
            x = x + (rng.standard_normal(len(x)) * noise_std).astype(np.float32)
        return x.astype(np.float32), {"gain_db": g_db, "snr_db": snr}

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        # wav2vec2-base's feature extractor uses per-utterance zero-mean/unit-variance normalisation (do_normalize=True)
        if len(x) < 400:  # wav2vec2 conv stack needs >= 400 samples (25 ms) to produce one frame
            x = np.pad(x, (0, 400 - len(x)))
        if self.normalize:
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        return x.astype(np.float32)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        x = read_wav(r.audio_path, self.max_samples)  # lazy read + truncation
        aug = {}
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            x, aug = self.augment(x, rng)
        x = self.preprocess(x)
        return {"wave": torch.from_numpy(x), "text": r.text, "score": float(r.score), "sample_id": r.sample_id,
                "orig_idx": int(r.orig_idx), "aug": aug}


class Collator:
    """Pads waveforms (zeros) and tokenises transcripts with dynamic padding. Picklable for Windows spawn workers."""

    def __init__(self, tokenizer, max_text_tokens: int):
        self.tok = tokenizer
        self.max_text_tokens = max_text_tokens

    def __call__(self, batch: list[dict]) -> dict:
        lens = torch.tensor([b["wave"].numel() for b in batch], dtype=torch.long)
        wave_pad = torch.zeros(len(batch), int(lens.max()))
        for j, b in enumerate(batch):
            wave_pad[j, : b["wave"].numel()] = b["wave"]
        enc = self.tok([b["text"] for b in batch], padding=True, truncation=True, max_length=self.max_text_tokens,
                       return_tensors="pt")
        return {"wave": wave_pad, "wave_lens": lens, "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "token_type_ids": enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])),
                "score": torch.tensor([b["score"] for b in batch], dtype=torch.float32),
                "sample_id": [b["sample_id"] for b in batch], "orig_idx": [b["orig_idx"] for b in batch]}


# ----------------------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------------------
class LayerWeightedSum(nn.Module):
    """Learnable softmax-weighted sum over encoder hidden layers (one scalar per layer)."""

    def __init__(self, n_layers: int):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))  # uniform at init

    def forward(self, hs: torch.Tensor) -> torch.Tensor:  # hs: (L, B, T, H)
        w = torch.softmax(self.layer_logits, dim=0)
        return torch.einsum("l,lbth->bth", w, hs)


class MaskedAttentionPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:  # pad_mask True = padding
        s = self.score(x).squeeze(-1).masked_fill(pad_mask, float("-inf"))
        w = torch.softmax(s, dim=1)
        return torch.bmm(w.unsqueeze(1), x).squeeze(1)


def masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:  # valid True = real token
    v = valid.unsqueeze(-1).to(x.dtype)
    return (x * v).sum(1) / v.sum(1).clamp_min(1.0)


def masked_max(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(1).values


def build_encoders(audio_name: str, text_name: str, tiny_debug: bool = False):
    from transformers import AutoTokenizer, BertConfig, BertModel, Wav2Vec2Config, Wav2Vec2Model

    tokenizer = AutoTokenizer.from_pretrained(text_name)
    if tiny_debug:  # randomly initialised tiny encoders: only for fast unit tests, never for real training
        a = Wav2Vec2Model(Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                         intermediate_size=64, conv_dim=(32,) * 7, num_conv_pos_embeddings=16,
                                         num_conv_pos_embedding_groups=4, mask_time_prob=0.0))
        t = BertModel(BertConfig(vocab_size=tokenizer.vocab_size, hidden_size=32, num_hidden_layers=2,
                                 num_attention_heads=2, intermediate_size=64), add_pooling_layer=False)
    else:
        a = Wav2Vec2Model.from_pretrained(audio_name)
        t = BertModel.from_pretrained(text_name, add_pooling_layer=False)
    return a, t, tokenizer


class GrammarScorer(nn.Module):
    def __init__(self, audio_encoder: nn.Module, text_encoder: nn.Module, d: int = 256, n_heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.audio_encoder = audio_encoder
        self.text_encoder = text_encoder
        for enc in (self.audio_encoder, self.text_encoder):
            enc.eval()
            for p in enc.parameters():
                p.requires_grad_(False)
        ha, la = audio_encoder.config.hidden_size, audio_encoder.config.num_hidden_layers + 1  # +1: embedding output
        ht, lt = text_encoder.config.hidden_size, text_encoder.config.num_hidden_layers + 1

        # audio stream
        self.audio_layers = LayerWeightedSum(la)
        self.audio_proj = nn.Linear(ha, d)
        self.audio_tf = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d, dropout=dropout,
                                                   batch_first=True)
        self.audio_pool = MaskedAttentionPool(d)
        # text stream
        self.text_layers = LayerWeightedSum(lt)
        self.text_proj = nn.Linear(ht, d)
        self.text_gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.text_pool_proj = nn.Linear(2 * d, d)
        # cross-modal
        self.cross_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        # fusion + head
        self.gate = nn.Linear(3 * d, 3 * d)  # gate logits per source (3) and per dimension (d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.d = d

    def train(self, mode: bool = True):
        super().train(mode)
        # frozen encoders always stay in eval: no dropout, and for wav2vec2 no SpecAugment masking / LayerDrop
        self.audio_encoder.eval()
        self.text_encoder.eval()
        return self

    def init_output_bias(self, mean_score: float) -> None:
        """Start predictions at the training-set mean instead of 3.0 (helps a tiny dataset converge)."""
        p = min(max((mean_score - SCORE_MIN) / (SCORE_MAX - SCORE_MIN), 1e-3), 1 - 1e-3)
        with torch.no_grad():
            self.head[-1].bias.fill_(math.log(p / (1 - p)))

    @torch.no_grad()
    def encode_audio(self, wave: torch.Tensor, wave_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run frozen wav2vec2 on each clip *unpadded*: wav2vec2-base uses GroupNorm in its first conv layer and was
        trained without attention masks, so zero padding would change the features of shorter clips. Per-clip calls
        make features exactly independent of batch composition (and cost no extra compute on CPU)."""
        outs = []
        for i in range(wave.size(0)):
            o = self.audio_encoder(wave[i : i + 1, : int(wave_lens[i])], output_hidden_states=True)
            outs.append(torch.stack(o.hidden_states, 0)[:, 0])  # (L, T_i, H)
        frame_lens = torch.tensor([h.size(1) for h in outs], device=wave.device)
        L, H, T = outs[0].size(0), outs[0].size(2), int(frame_lens.max())
        hs = wave.new_zeros(L, len(outs), T, H)
        for i, h in enumerate(outs):
            hs[:, i, : h.size(1)] = h
        return hs, frame_lens

    @torch.no_grad()
    def encode_text(self, input_ids, attention_mask, token_type_ids) -> torch.Tensor:
        o = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
                              output_hidden_states=True)
        return torch.stack(o.hidden_states, 0)  # (L, B, T, H)

    def forward(self, wave, wave_lens, input_ids, attention_mask, token_type_ids=None, return_aux: bool = False):
        # ---- audio stream ----
        a_hs, frame_lens = self.encode_audio(wave, wave_lens)
        T_a = a_hs.size(2)
        a_pad = torch.arange(T_a, device=wave.device)[None, :] >= frame_lens[:, None]  # True = padding
        a_seq = self.audio_proj(self.audio_layers(a_hs))
        a_seq = self.audio_tf(a_seq, src_key_padding_mask=a_pad)
        a_seq = a_seq.masked_fill(a_pad.unsqueeze(-1), 0.0)
        a_vec = self.audio_pool(a_seq, a_pad)

        # ---- text stream ----
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        t_hs = self.encode_text(input_ids, attention_mask, token_type_ids)
        t_valid = attention_mask.bool()
        t_lens = attention_mask.sum(1)
        t_in = self.text_proj(self.text_layers(t_hs))
        packed = pack_padded_sequence(t_in, t_lens.cpu(), batch_first=True, enforce_sorted=False)
        t_out, _ = self.text_gru(packed)
        t_seq, _ = pad_packed_sequence(t_out, batch_first=True, total_length=t_in.size(1))  # pads are exact zeros
        t_vec = self.text_pool_proj(torch.cat([masked_mean(t_seq, t_valid), masked_max(t_seq, t_valid)], dim=-1))

        # ---- cross-modal attention: text queries, audio keys/values ----
        attn, _ = self.cross_attn(t_seq, a_seq, a_seq, key_padding_mask=a_pad, need_weights=False)
        x = self.cross_norm(t_seq + attn)
        c_vec = masked_mean(x, t_valid)

        # ---- three-way gated fusion ----
        srcs = torch.stack([a_vec, t_vec, c_vec], dim=1)  # (B, 3, d)
        gate_logits = self.gate(torch.cat([a_vec, t_vec, c_vec], dim=-1)).view(-1, 3, self.d)
        gates = torch.softmax(gate_logits, dim=1)  # softmax over the 3 sources, per dimension
        fused = (gates * srcs).sum(1)

        # ---- head: bounded output ----
        z = self.head(fused).squeeze(-1)
        pred = SCORE_MIN + (SCORE_MAX - SCORE_MIN) * torch.sigmoid(z)
        if return_aux:
            return pred, {"gates": gates, "a": a_vec, "t": t_vec, "c": c_vec, "frame_lens": frame_lens}
        return pred


# ----------------------------------------------------------------------------------------------------------------------
# Optimizer / schedule / loss
# ----------------------------------------------------------------------------------------------------------------------
HEAD_PREFIXES = ("audio_layers.", "text_layers.", "gate.", "head.")  # -> lr_head; everything else trainable -> lr_seq


def build_param_groups(model: nn.Module, lr_seq: float, lr_head: float, wd: float) -> list[dict]:
    """Four groups: {sequence, head} x {decay, no_decay}.

    no_decay = biases, LayerNorm weights, layer-weight scalars. Sequence = projections (incl. pooling projections),
    Transformer layer, GRU, cross-attention (+ its LayerNorm). Head = layer-weight scalars, gate, MLP head.
    """
    norm_param_ids = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    groups = {k: {"params": [], "names": []} for k in ("seq_decay", "seq_no_decay", "head_decay", "head_no_decay")}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = n.startswith(HEAD_PREFIXES)
        no_decay = n.endswith("bias") or "bias_" in n.split(".")[-1] or id(p) in norm_param_ids \
            or n.endswith("layer_logits")
        key = ("head" if is_head else "seq") + ("_no_decay" if no_decay else "_decay")
        groups[key]["params"].append(p)
        groups[key]["names"].append(n)
    out = []
    for k, g in groups.items():
        out.append({"params": g["params"], "names": g["names"], "group_name": k,
                    "lr": lr_head if k.startswith("head") else lr_seq,
                    "weight_decay": 0.0 if k.endswith("no_decay") else wd})
    return out


def warmup_cosine(optimizer, warmup_steps: int, total_steps: int):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)  # linear warmup, first step already > 0
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def compute_loss(pred, target, w_l1: float, w_mse: float):
    l1 = F.l1_loss(pred, target)
    mse = F.mse_loss(pred, target)
    return w_l1 * l1 + w_mse * mse, l1, mse


@torch.no_grad()
def evaluate(model, loader, device, w_l1, w_mse) -> dict:
    model.eval()
    preds, trues, ids, idxs = [], [], [], []
    for b in loader:
        p = model(b["wave"].to(device), b["wave_lens"].to(device), b["input_ids"].to(device),
                  b["attention_mask"].to(device), b["token_type_ids"].to(device))
        preds.append(p.cpu())
        trues.append(b["score"])
        ids += b["sample_id"]
        idxs += b["orig_idx"]
    p, y = torch.cat(preds), torch.cat(trues)
    total, l1, mse = compute_loss(p, y, w_l1, w_mse)  # over the whole set, not averaged per batch
    return {"loss": total.item(), "l1": l1.item(), "mse": mse.item(), "pearson": pearson(p.numpy(), y.numpy()),
            "rmse": rmse(p.numpy(), y.numpy()), "preds": p.numpy(), "trues": y.numpy(), "ids": ids, "orig_idx": idxs}


def trainable_state_dict(model: nn.Module) -> dict:
    return {k: v for k, v in model.state_dict().items()
            if not k.startswith(("audio_encoder.", "text_encoder."))}


def make_loader(ds, collate, batch_size, shuffle, num_workers, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=collate,
                      worker_init_fn=seed_worker, generator=g, persistent_workers=False)


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------
def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--metadata", default=None, help="csv/tsv/json(l); auto-detected in data_dir if omitted")
    ap.add_argument("--audio_dir", default=None)
    ap.add_argument("--id_col", default=None)
    ap.add_argument("--audio_col", default=None)
    ap.add_argument("--score_col", default=None)
    ap.add_argument("--text_col", default=None)
    ap.add_argument("--split_col", default=None)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--max_audio_sec", type=float, default=30.0)
    ap.add_argument("--max_text_tokens", type=int, default=256)
    ap.add_argument("--no_normalize", action="store_true", help="disable per-utterance waveform normalisation")
    ap.add_argument("--asr_model", default="openai/whisper-base", help="only used if there is no transcript column")
    ap.add_argument("--asr_cache", default="cache/asr_transcripts.csv")
    # model
    ap.add_argument("--audio_model", default="facebook/wav2vec2-base")
    ap.add_argument("--text_model", default="bert-base-uncased")
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--tiny_debug", action="store_true", help="tiny random encoders (tests only)")
    # optimisation
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr_seq", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--w_l1", type=float, default=0.5)
    ap.add_argument("--w_mse", type=float, default=0.5)
    # misc
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out_dir", default="runs/exp")
    ap.add_argument("--max_train_batches", type=int, default=0, help=">0: cap batches/epoch (smoke tests)")
    args = ap.parse_args(argv)
    errs = []
    if args.d_model % 4 or args.d_model % 2:
        errs.append("--d_model must be divisible by 4 (4 attention heads) and 2 (BiGRU halves)")
    if args.w_l1 < 0 or args.w_mse < 0 or args.w_l1 + args.w_mse == 0:
        errs.append("--w_l1/--w_mse must be >= 0 and not both 0")
    if args.batch_size < 1 or args.epochs < 1 or args.num_workers < 0:
        errs.append("--batch_size/--epochs must be >= 1, --num_workers >= 0")
    if args.max_audio_sec <= 0 or not 0 < args.val_frac < 1 or not 0 <= args.warmup_ratio < 1:
        errs.append("--max_audio_sec > 0, 0 < --val_frac < 1, 0 <= --warmup_ratio < 1 required")
    if min(args.lr_seq, args.lr_head) <= 0 or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        errs.append("learning rates > 0, weight_decay >= 0, 0 <= dropout < 1 required")
    if errs:
        ap.error("; ".join(errs))
    return args


def main(argv=None):
    args = get_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[setup] device={device} torch={torch.__version__} seed={args.seed}")

    df = load_metadata(args)
    if df.score.isna().any():
        raise ValueError("training needs a score for every row (is this the unlabeled test.csv?)")
    if ((df.score < SCORE_MIN) | (df.score > SCORE_MAX)).any():
        raise ValueError(f"scores outside [{SCORE_MIN}, {SCORE_MAX}]: the sigmoid head could never fit them")
    if df.sample_id.duplicated().any():
        raise ValueError(f"duplicate sample ids: {df.sample_id[df.sample_id.duplicated()].tolist()}")
    tr_df, va_df = make_split(df, args.val_frac, args.seed)
    print(f"[data] train={len(tr_df)} val={len(va_df)}\n       train scores "
          f"{tr_df.score.value_counts().sort_index().to_dict()}\n       val scores   "
          f"{va_df.score.value_counts().sort_index().to_dict()}")

    audio_enc, text_enc, tok = build_encoders(args.audio_model, args.text_model, args.tiny_debug)
    model = GrammarScorer(audio_enc, text_enc, d=args.d_model, dropout=args.dropout).to(device)
    model.init_output_bias(float(tr_df.score.mean()))

    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[params] frozen={n_frozen:,} trainable={n_train:,} total={n_frozen + n_train:,}")

    collate = Collator(tok, args.max_text_tokens)
    tr_ds = GrammarDataset(tr_df, args.max_audio_sec, train=True, seed=args.seed, normalize=not args.no_normalize)
    va_ds = GrammarDataset(va_df, args.max_audio_sec, train=False, seed=args.seed, normalize=not args.no_normalize)
    tr_dl = make_loader(tr_ds, collate, args.batch_size, True, args.num_workers, args.seed)
    va_dl = make_loader(va_ds, collate, args.batch_size, False, args.num_workers, args.seed)

    groups = build_param_groups(model, args.lr_seq, args.lr_head, args.weight_decay)
    optim = torch.optim.AdamW(groups, lr=args.lr_seq, weight_decay=args.weight_decay)  # per-group lr/wd override
    print(f"[optim] AdamW with {len(optim.param_groups)} parameter groups:")
    for g in optim.param_groups:
        print(f"  - {g['group_name']:<14} lr={g['lr']:.1e} weight_decay={g['weight_decay']:.2f} "
              f"tensors={len(g['params']):>3} params={sum(p.numel() for p in g['params']):>9,}")
        print(f"      e.g. {', '.join(g['names'][:4])}{' ...' if len(g['names']) > 4 else ''}")

    steps_per_epoch = math.ceil(len(tr_ds) / args.batch_size)
    if args.max_train_batches > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_train_batches)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(args.warmup_ratio * total_steps)))
    sched = warmup_cosine(optim, warmup_steps, total_steps)
    print(f"[sched] linear warmup {warmup_steps} steps -> cosine decay, total {total_steps} optimizer steps")
    print(f"[loss] total = {args.w_l1} * L1 + {args.w_mse} * MSE   |   output range: 1 + 4*sigmoid(z) in (1, 5)")

    best_rmse, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        tr_ds.set_epoch(epoch)
        model.train()
        t0 = time.time()
        s_tot = s_l1 = s_mse = 0.0
        n_seen, gnorms = 0, []
        for step, b in enumerate(tr_dl):
            if args.max_train_batches and step >= args.max_train_batches:
                break
            pred = model(b["wave"].to(device), b["wave_lens"].to(device), b["input_ids"].to(device),
                         b["attention_mask"].to(device), b["token_type_ids"].to(device))
            y = b["score"].to(device)
            loss, l1, mse = compute_loss(pred, y, args.w_l1, args.w_mse)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip)
            optim.step()
            sched.step()  # once per optimizer step
            bs = y.numel()
            s_tot, s_l1, s_mse, n_seen = s_tot + loss.item() * bs, s_l1 + l1.item() * bs, s_mse + mse.item() * bs, \
                n_seen + bs
            gnorms.append(gn.item())
            print(f"  ep{epoch} step {step + 1}/{steps_per_epoch} loss={loss.item():.4f} l1={l1.item():.4f} "
                  f"mse={mse.item():.4f} gnorm={gn.item():.3f} lr_seq={optim.param_groups[0]['lr']:.2e} "
                  f"lr_head={optim.param_groups[2]['lr']:.2e} ({time.time() - t0:.0f}s)", flush=True)
        val = evaluate(model, va_dl, device, args.w_l1, args.w_mse)
        aw = torch.softmax(model.audio_layers.layer_logits, 0)
        tw = torch.softmax(model.text_layers.layer_logits, 0)
        rec = {"epoch": epoch, "train_loss": s_tot / n_seen, "train_l1": s_l1 / n_seen, "train_mse": s_mse / n_seen,
               "grad_norm_mean": float(np.mean(gnorms)), "grad_norm_last": gnorms[-1], "val_loss": val["loss"],
               "val_l1": val["l1"], "val_mse": val["mse"], "val_pearson": val["pearson"], "val_rmse": val["rmse"]}
        history.append(rec)
        print(f"[epoch {epoch}/{args.epochs}] train: loss={rec['train_loss']:.4f} L1={rec['train_l1']:.4f} "
              f"MSE={rec['train_mse']:.4f} grad_norm(mean/last)={rec['grad_norm_mean']:.3f}/{rec['grad_norm_last']:.3f}"
              f" | val: loss={val['loss']:.4f} L1={val['l1']:.4f} MSE={val['mse']:.4f} "
              f"Pearson={val['pearson']:.4f} RMSE={val['rmse']:.4f} | pred range "
              f"[{val['preds'].min():.2f}, {val['preds'].max():.2f}] | {time.time() - t0:.0f}s", flush=True)
        base = rmse(np.full_like(val["trues"], tr_df.score.mean()), val["trues"])
        print(f"    reference: constant train-mean predictor ({tr_df.score.mean():.3f}) val RMSE={base:.4f} -> model is "
              f"{'better' if val['rmse'] < base else 'NOT better'} than the baseline", flush=True)
        print(f"    audio layer weights max={aw.max():.3f}@{int(aw.argmax())}  text layer weights "
              f"max={tw.max():.3f}@{int(tw.argmax())}", flush=True)

        ckpt = {"model": trainable_state_dict(model), "args": vars(args), "epoch": epoch,
                "val": {k: rec[k] for k in ("val_loss", "val_pearson", "val_rmse")},
                "train_ids": tr_df.sample_id.tolist(), "val_ids": va_df.sample_id.tolist(),
                # stored so test.py can prove the reloaded checkpoint reproduces these exact predictions
                "val_pred_by_id": {i: float(p) for i, p in zip(val["ids"], val["preds"])}}
        torch.save(ckpt, out_dir / "last.pt")
        if val["rmse"] < best_rmse:
            best_rmse = val["rmse"]
            torch.save(ckpt, out_dir / "best.pt")
            print(f"    saved best checkpoint (val RMSE {best_rmse:.4f}) -> {out_dir / 'best.pt'}", flush=True)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"[done] checkpoints in {out_dir} (last.pt, best.pt)")


if __name__ == "__main__":
    main()
