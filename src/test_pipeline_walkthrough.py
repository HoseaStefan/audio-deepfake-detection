"""
WALKTHROUGH PIPELINE (1 data, semua tahap dicetak + penjelasan)

Letakkan file ini di folder yang sama dengan model.py, lcnn.py, mfm.py,
aggregation.py, preprocessing.py, dan xlsr.py.

Contoh pemakaian:

    # 1 data pertama dari train_balanced.csv, mean/weighted 18 layer
    python test_pipeline_walkthrough.py --num-layers 18

    # pilih data ke-10, atau audio tertentu
    python test_pipeline_walkthrough.py --index 10
    python test_pipeline_walkthrough.py --audio C:\\path\\LA_T_1138215.flac --label bonafide

    # pakai bobot hasil training (LCNN + layer_weights bila ada)
    python test_pipeline_walkthrough.py --checkpoint C:\\TugasAkhir\\checkpoints\\best_mean_24_balanced_no_rawboost.pt

    # tanpa XLS-R / tanpa audio (data acak, hanya untuk melihat bentuk tensor)
    python test_pipeline_walkthrough.py --dummy

Catatan: tanpa --checkpoint, LCNN masih berbobot acak sehingga prediksi
tidak bermakna. Yang dilihat di sini adalah BENTUK dan ALUR datanya.
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from aggregation import last_layer, mean_pooling, WeightedSum
from lcnn import LCNN


# ============================================================
# HELPER CETAK
# ============================================================

def title(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def subtitle(text):
    print("\n" + "-" * 78)
    print(text)
    print("-" * 78)


def note(text):
    print("  > " + text)


def stat(name, t):
    """Cetak bentuk dan statistik singkat sebuah tensor."""
    t = t.detach().float()
    print(
        f"  {name:<34} shape={str(tuple(t.shape)):<20} "
        f"min={t.min().item():+.4f}  max={t.max().item():+.4f}  "
        f"mean={t.mean().item():+.4f}  std={t.std().item():.4f}"
    )


# ============================================================
# ARGUMEN
# ============================================================

def parse_args():
    project_root = Path(__file__).resolve().parent.parent

    p = argparse.ArgumentParser()
    p.add_argument(
        "--csv",
        default=str(project_root / "dataset" / "train_balanced.csv"),
        help="CSV berisi kolom file_path dan label (bonafide/spoof)",
    )
    p.add_argument("--index", type=int, default=0, help="baris ke-berapa di CSV")
    p.add_argument("--audio", default=None, help="jalur audio langsung (mengabaikan CSV)")
    p.add_argument("--label", default=None, help="bonafide / spoof (dipakai bersama --audio)")
    p.add_argument("--num-layers", type=int, default=18, choices=[6, 12, 18, 24])
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--dummy", action="store_true",
                   help="data acak, tanpa memuat XLS-R dan audio")
    return p.parse_args()


# ============================================================
# TAHAP 0 - AMBIL SATU DATA
# ============================================================

def get_sample(args):
    if args.dummy:
        return None, 1, "spoof", "DUMMY"

    if args.audio is not None:
        label_text = (args.label or "spoof").lower()
        return args.audio, (0 if label_text == "bonafide" else 1), label_text, Path(args.audio).stem

    import pandas as pd

    df = pd.read_csv(args.csv)
    row = df.iloc[args.index]
    label_text = str(row["label"]).lower()
    label = 0 if label_text == "bonafide" else 1
    return row["file_path"], label, label_text, str(row.get("file_id", args.index))


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()
    n = args.num_layers
    torch.manual_seed(0)

    # --------------------------------------------------------
    title("TAHAP 0 - SATU DATA YANG DIUJI")
    # --------------------------------------------------------
    audio_path, label, label_text, file_id = get_sample(args)
    print(f"  file_id      : {file_id}")
    print(f"  audio        : {audio_path}")
    print(f"  label        : {label_text}  (target = {label}; 0 = bonafide, 1 = spoof)")
    print(f"  num_layers   : {n}")
    if args.dummy:
        note("MODE DUMMY: waveform dan hidden state adalah angka acak.")

    # --------------------------------------------------------
    title("TAHAP 1 - PRAPEMROSESAN AUDIO")
    # --------------------------------------------------------
    if args.dummy:
        waveform = torch.randn(96000) * 0.1
    else:
        import torchaudio
        from preprocessing import preprocess_audio, TARGET_LENGTH, TARGET_SAMPLE_RATE

        raw, sr = torchaudio.load(audio_path)
        print(f"  audio asli   : shape={tuple(raw.shape)}, sample rate={sr} Hz, "
              f"durasi={raw.shape[1] / sr:.2f} detik")

        waveform = preprocess_audio(audio_path)

        if raw.shape[1] < TARGET_LENGTH:
            note(f"audio lebih pendek dari {TARGET_LENGTH} sampel -> di-PADDING nol di akhir "
                 f"({TARGET_LENGTH - raw.shape[1]} sampel nol ditambahkan).")
        elif raw.shape[1] > TARGET_LENGTH:
            note(f"audio lebih panjang dari {TARGET_LENGTH} sampel -> di-TRUNCATE, "
                 f"hanya {TARGET_LENGTH} sampel pertama dipakai.")
        else:
            note("panjang audio tepat 96.000 sampel, tidak diubah.")

    stat("waveform (output preprocessing)", waveform)
    note("bentuk [96000] = 6 detik x 16.000 sampel/detik, kanal mono.")
    note("ini adalah masukan XLS-R; belum ada dimensi batch (ditambahkan pada tahap 2).")

    # --------------------------------------------------------
    title("TAHAP 2 - EKSTRAKSI FITUR XLS-R 300M (FROZEN)")
    # --------------------------------------------------------
    if args.dummy:
        hidden_states = tuple(
            torch.randn(1, 299, 1024) * (1.0 + 0.05 * i) for i in range(25)
        )
    else:
        from xlsr import XLSRFeatureExtractor

        extractor = XLSRFeatureExtractor(device="cpu")
        hidden_states = extractor.extract(waveform)

    print(f"\n  jumlah hidden state : {len(hidden_states)}")
    print(f"  bentuk tiap tensor  : {tuple(hidden_states[0].shape)}  = [batch, waktu T, dimensi D]")
    print("\n  Rincian (index = posisi di tuple hidden_states):")
    for i in [0, 1, 2, 6, 12, 18, 24]:
        h = hidden_states[i]
        tag = "representasi sebelum Transformer" if i == 0 else f"keluaran Transformer layer {i}"
        print(f"    hidden_states[{i:02d}] {str(tuple(h.shape)):<16} mean={h.mean().item():+.4f} "
              f"std={h.std().item():.4f}   <- {tag}")
    note("batch = 1 karena hanya 1 audio.")
    note("T = 299 dari rumus floor((96000 - 400) / 320) + 1 (1 vektor tiap 20 ms).")
    note("D = 1024 = dimensi tersembunyi XLS-R 300M.")
    note("hidden_states[0] TIDAK dipakai agregasi; yang dipakai hanya index 1 sampai 24.")

    # --------------------------------------------------------
    title(f"TAHAP 3 - AGREGASI LAYER (n = {n})")
    # --------------------------------------------------------
    note("Agregasi menggabungkan n tensor [1, 299, 1024] menjadi SATU tensor [1, 299, 1024].")
    note(f"Layer yang dilibatkan: hidden_states[1] sampai hidden_states[{n}] "
         f"(n layer PERTAMA, bukan n layer terakhir).")

    # ---- 3A. Last (pembanding) ----
    subtitle("3A. Last (E1, pembanding)")
    last = last_layer(hidden_states, layer=24)
    stat("Last: hidden_states[24]", last)
    note("tidak ada penggabungan, langsung memakai layer 24.")

    # ---- 3B. Mean ----
    subtitle("3B. Mean")
    layers = hidden_states[1:n + 1]
    stacked = torch.stack(layers, dim=0)
    print(f"  langkah 1: torch.stack({n} tensor, dim=0)        -> {tuple(stacked.shape)}   [n, batch, T, D]")
    mean_feat = torch.mean(stacked, dim=0)
    print(f"  langkah 2: torch.mean(..., dim=0) (rata-rata antar layer) -> {tuple(mean_feat.shape)}   [batch, T, D]")

    same = torch.allclose(mean_feat, mean_pooling(hidden_states, n), atol=1e-6)
    print(f"  cocok dengan mean_pooling() milik aggregation.py : {same}")

    b, t, d = 0, 0, 0
    values = [hidden_states[i][b, t, d].item() for i in range(1, n + 1)]
    print(f"\n  Contoh 1 angka (batch={b}, waktu={t}, dimensi={d}):")
    print("    nilai tiap layer  : " + ", ".join(f"{v:+.3f}" for v in values[:6]) + (" ..." if n > 6 else ""))
    print(f"    rata-rata manual  : {sum(values) / n:+.6f}")
    print(f"    hasil Mean        : {mean_feat[b, t, d].item():+.6f}")
    note("rata-rata dihitung antar layer pada posisi (waktu, dimensi) yang sama; "
         "sumbu waktu TIDAK dirata-ratakan, jadi T = 299 tetap.")
    stat("Mean (output)", mean_feat)

    # ---- 3C. Weighted ----
    subtitle("3C. Weighted")
    ws = WeightedSum(num_layers=n)
    print(f"  layer_weights (parameter, nilai awal nol) : shape={tuple(ws.layer_weights.shape)}")
    print(f"    nilai mentah : {[round(v, 3) for v in ws.layer_weights.detach()[:6].tolist()]}"
          + (" ..." if n > 6 else ""))

    alpha = torch.softmax(ws.layer_weights, dim=0)
    print(f"\n  langkah 1: softmax(layer_weights)          -> bobot alpha, jumlah = {alpha.sum().item():.4f}")
    print(f"    alpha : {[round(v, 4) for v in alpha.detach()[:6].tolist()]}" + (" ..." if n > 6 else ""))
    print(f"    (nilai awal nol -> semua alpha = 1/{n} = {1 / n:.4f})")

    alpha_view = alpha.view(n, 1, 1, 1)
    print(f"  langkah 2: alpha di-reshape                -> {tuple(alpha_view.shape)}   agar bisa dikali stacked")
    weighted_stack = stacked * alpha_view
    print(f"  langkah 3: stacked * alpha                 -> {tuple(weighted_stack.shape)}   [n, batch, T, D]")
    weighted_feat = weighted_stack.sum(dim=0)
    print(f"  langkah 4: sum(dim=0)                      -> {tuple(weighted_feat.shape)}   [batch, T, D]")

    same = torch.allclose(weighted_feat, ws(hidden_states), atol=1e-6)
    print(f"  cocok dengan WeightedSum.forward()          : {same}")

    diff = (weighted_feat - mean_feat).abs().max().item()
    print(f"\n  selisih maksimum Weighted vs Mean pada nilai awal : {diff:.2e}")
    note("saat bobot masih nol, Weighted SAMA dengan Mean. Perbedaan baru muncul "
         "jika layer_weights berubah dari nol.")
    stat("Weighted (output)", weighted_feat)

    # ---- 3D. Ilustrasi jika bobot berbeda ----
    subtitle("3D. Ilustrasi: apa yang terjadi bila bobot tidak seragam")
    demo = WeightedSum(num_layers=n)
    demo.layer_weights.data = torch.linspace(-1.0, 1.0, n)
    demo_alpha = demo.get_weights()
    print(f"  layer_weights contoh  : linspace(-1, 1, {n})")
    print(f"  alpha layer 1 = {demo_alpha[0].item():.4f}  |  alpha layer {n} = {demo_alpha[-1].item():.4f}  "
          f"|  jumlah = {demo_alpha.sum().item():.4f}")
    demo_feat = demo(hidden_states)
    print(f"  selisih maksimum vs Mean : {(demo_feat - mean_feat).abs().max().item():.4f}")
    note("layer dengan bobot besar berkontribusi lebih pada hasil akhir; "
         "bentuk output tetap [1, 299, 1024].")

    # --------------------------------------------------------
    title("TAHAP 4 - LCNN: MASUKAN, TIAP BLOK, DAN KELUARAN")
    # --------------------------------------------------------
    lcnn = LCNN(num_classes=2)
    ckpt_info = "LCNN berbobot ACAK (belum dilatih)"

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        lcnn_state = {k[len("lcnn."):]: v for k, v in state.items() if k.startswith("lcnn.")}
        lcnn.load_state_dict(lcnn_state)
        ckpt_info = f"LCNN dari checkpoint: {args.checkpoint}"
        key = "weighted_sum.layer_weights"
        if key in state and state[key].shape[0] == n:
            ws.layer_weights.data.copy_(state[key])
            weighted_feat = ws(hidden_states)
            print(f"  layer_weights dari checkpoint: {[round(v, 4) for v in ws.get_weights()[:6].tolist()]} ...")
    lcnn.eval()
    print(f"  {ckpt_info}")

    total = sum(p.numel() for p in lcnn.parameters())
    print(f"  jumlah parameter LCNN : {total:,}")

    def walk(feat, name):
        subtitle(f"4. Alur LCNN dengan masukan hasil agregasi {name}")
        with torch.no_grad():
            print(f"  masukan agregasi        : {tuple(feat.shape)}   [batch, T, D]")
            x = feat.transpose(1, 2)
            print(f"  transpose(1, 2)         : {tuple(x.shape)}   [batch, kanal=D, T]  (format Conv1d)")

            for i in range(1, 5):
                conv = getattr(lcnn, f"conv{i}")
                mfm = getattr(lcnn, f"mfm{i}")
                pool = getattr(lcnn, f"pool{i}")

                x_conv = conv(x)
                c = x_conv.shape[1] // 2
                x_mfm = mfm(x_conv)
                x_pool = pool(x_mfm)

                print(f"\n  Blok {i}:")
                print(f"    Conv1d  {conv.in_channels:>4} -> {conv.out_channels:<4}      : {tuple(x_conv.shape)}")
                print(f"    MFM     {2 * c:>4} -> {c:<4}      : {tuple(x_mfm.shape)}")
                print(f"    MaxPool1d (2, 2)        : {tuple(x_pool.shape)}   (T dibagi 2, dibulatkan ke bawah)")

                if i == 1:
                    a = x_conv[0, 0, 0].item()
                    bb = x_conv[0, c, 0].item()
                    print(f"    contoh MFM (kanal 0 vs kanal {c}, waktu 0): "
                          f"max({a:+.4f}, {bb:+.4f}) = {x_mfm[0, 0, 0].item():+.4f}")
                    note("MFM membandingkan kanal j dengan kanal j + C lalu memilih yang terbesar, "
                         "sehingga jumlah kanal menjadi setengah.")
                x = x_pool

            g = lcnn.global_pool(x)
            print(f"\n  AdaptiveAvgPool1d(1)    : {tuple(g.shape)}   (rata-rata sepanjang waktu -> 1 nilai per kanal)")
            g = g.squeeze(-1)
            print(f"  squeeze                 : {tuple(g.shape)}   = vektor ringkasan 1 audio")

            f1 = lcnn.fc1(g)
            print(f"  Linear 256 -> 128       : {tuple(f1.shape)}")
            f2 = lcnn.mfm_fc(f1)
            print(f"  MFM 128 -> 64           : {tuple(f2.shape)}")
            logits = lcnn.fc2(f2)
            print(f"  Linear 64 -> 2 (logit)  : {tuple(logits.shape)}   -> {[round(v, 4) for v in logits[0].tolist()]}")

            same = torch.allclose(logits, lcnn(feat), atol=1e-5)
            print(f"  cocok dengan lcnn(feat) langsung : {same}")

            probs = torch.softmax(logits, dim=1)
            pred = int(torch.argmax(logits, dim=1).item())
            print(f"\n  softmax                 : P(bonafide)={probs[0, 0].item():.4f}   "
                  f"P(spoof)={probs[0, 1].item():.4f}   (jumlah = {probs.sum().item():.4f})")
            print(f"  prediksi (argmax)       : {pred} = {'spoof' if pred == 1 else 'bonafide'}")
            print(f"  label sebenarnya        : {label} = {label_text}   -> "
                  f"{'BENAR' if pred == label else 'SALAH'}")
            note("skor untuk EER = P(spoof) = probs[:, 1]; EER memakai skor kontinu ini, "
                 "bukan hasil argmax.")
        return logits

    logits_mean = walk(mean_feat, f"Mean (n={n})")
    logits_weighted = walk(weighted_feat, f"Weighted (n={n})")

    subtitle("Perbandingan logit Mean vs Weighted")
    print(f"  Mean     : {[round(v, 4) for v in logits_mean[0].tolist()]}")
    print(f"  Weighted : {[round(v, 4) for v in logits_weighted[0].tolist()]}")
    note("jika layer_weights masih nol (tanpa checkpoint), kedua logit identik "
         "karena fiturnya identik.")

    # --------------------------------------------------------
    title("TAHAP 5 - CEK: APAKAH layer_weights IKUT DILATIH?")
    # --------------------------------------------------------
    note("Dibandingkan dua versi optimizer: versi LAMA (bug, hanya LCNN) dan "
         "versi BARU (train_balanced_no_rawboost.py saat ini, LCNN + layer_weights, "
         "lr yang sama = 1e-4).")

    def run_training_step(optimizer_fn, label_tag):
        torch.manual_seed(0)
        lcnn_t = LCNN(num_classes=2)
        ws_t = WeightedSum(num_layers=n)

        optimizer = optimizer_fn(lcnn_t, ws_t)
        in_optimizer = any(
            p is ws_t.layer_weights
            for group in optimizer.param_groups
            for p in group["params"]
        )

        feat = ws_t(hidden_states)
        loss = F.cross_entropy(lcnn_t(feat), torch.tensor([label]))
        loss.backward()

        grad = ws_t.layer_weights.grad
        before = ws_t.layer_weights.detach().clone()
        optimizer.step()
        changed = not torch.equal(before, ws_t.layer_weights.detach())

        subtitle(f"5{label_tag}")
        print(f"  loss (cross-entropy)               : {loss.item():.4f}")
        print(f"  layer_weights.requires_grad        : {ws_t.layer_weights.requires_grad}")
        print(f"  layer_weights.grad setelah backward: "
              f"{'ada, norm = %.3e' % grad.norm().item() if grad is not None else 'None'}")
        print(f"  layer_weights ada di optimizer     : {in_optimizer}")
        print(f"  layer_weights berubah setelah step : {changed}")
        return in_optimizer, changed

    # ---- 5A. Versi LAMA (bug) ----
    def optimizer_lama(lcnn_t, ws_t):
        # BUG: optimizer hanya menerima parameter LCNN.
        # layer_weights punya requires_grad=True dan menerima gradien saat
        # backward(), tetapi optimizer.step() tidak pernah menyentuhnya
        # karena tidak terdaftar di param_groups manapun.
        return torch.optim.Adam(lcnn_t.parameters(), lr=1e-4)

    in_opt_lama, changed_lama = run_training_step(optimizer_lama, "A. Versi LAMA (bug)")
    if not changed_lama:
        note("gradien ADA, tetapi layer_weights TIDAK berubah -> bobot layer "
             "tetap seragam sepanjang training -> Weighted == Mean terus-menerus.")

    # ---- 5B. Versi BARU (sesuai train_balanced_no_rawboost.py saat ini) ----
    def optimizer_baru(lcnn_t, ws_t):
        # FIX: layer_weights didaftarkan sebagai grup parameter kedua,
        # dengan learning rate yang SAMA dengan LCNN (1e-4), sehingga semua
        # hyperparameter tetap seragam antar-eksperimen (E1-E9).
        return torch.optim.Adam(
            [
                {"params": lcnn_t.parameters(), "lr": 1e-4},
                {"params": [ws_t.layer_weights], "lr": 1e-4},
            ]
        )

    in_opt_baru, changed_baru = run_training_step(optimizer_baru, "B. Versi BARU (fix, lr sama = 1e-4)")
    if changed_baru:
        note("layer_weights sekarang IKUT diperbarui optimizer.step(). "
             "Pergeseran per langkah kecil (lr sama dengan LCNN), tetapi "
             "terakumulasi selama training sehingga Weighted berangsur "
             "berbeda dari Mean -- lihat log 'max |delta|' pada "
             "train_balanced_no_rawboost.py.")

    subtitle("Ringkasan Tahap 5")
    print(f"  {'':<28} {'ada di optimizer':<20} {'berubah setelah step'}")
    print(f"  {'Versi lama (bug)':<28} {str(in_opt_lama):<20} {changed_lama}")
    print(f"  {'Versi baru (fix)':<28} {str(in_opt_baru):<20} {changed_baru}")

    # --------------------------------------------------------
    title("RINGKASAN ALUR BENTUK DATA")
    # --------------------------------------------------------
    print("  audio (.flac)")
    print("    -> preprocessing        [96000]")
    print("    -> XLS-R                25 tensor [1, 299, 1024]   (index 0..24)")
    print(f"    -> agregasi layer 1..{n}   [1, 299, 1024]   (Mean atau Weighted)")
    print("    -> transpose            [1, 1024, 299]")
    print("    -> Blok 1 (conv+MFM+pool) [1, 128, 149]")
    print("    -> Blok 2               [1, 128, 74]")
    print("    -> Blok 3               [1, 256, 37]")
    print("    -> Blok 4               [1, 256, 18]")
    print("    -> global avg pool      [1, 256]")
    print("    -> Linear+MFM           [1, 64]")
    print("    -> Linear               [1, 2]  (logit)")
    print("    -> softmax              [P(bonafide), P(spoof)]  -> klasifikasi biner")
    print("\nSELESAI")


if __name__ == "__main__":
    main()