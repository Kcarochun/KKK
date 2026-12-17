import argparse
import os
import sys
import torch

sys.path.insert(0, "/home/vlad/pg/llama.cpp/gguf-py")
from gguf import GGUFReader, GGUFWriter

DEFAULT_SRC = "/home/vlad/ai/LFM3-1.7B-QAD-Q4_0.gguf"
DEFAULT_DST = "/home/vlad/ai/LFM3-1.7B-KKK-Q4_0.gguf"
DEFAULT_PT  = "/home/vlad/ai/1bit/KKK/weights/lfm3_kkk_heads.pt"

def inject_kkk_into_gguf(src_gguf: str, dst_gguf: str, ckpt_pt: str) -> None:
    if not os.path.exists(src_gguf):
        raise FileNotFoundError(f"Исходный GGUF не найден: {src_gguf}")
    if not os.path.exists(ckpt_pt):
        raise FileNotFoundError(f"Чекпоинт весов не найден: {ckpt_pt}")

    ckpt = torch.load(ckpt_pt, map_location="cpu", weights_only=True)
    patched_layers = sorted(int(il) for il in ckpt["patched_layers"])
    poly_dim = int(ckpt["poly_dim"])
    print(f"[1/4] Чекпоинт загружен: слои={patched_layers}, poly_dim={poly_dim}, step={ckpt.get('step')}")

    reader = GGUFReader(src_gguf, mode="r")
    arch = "lfm3"
    for field in reader.fields.values():
        if field.name == "general.architecture":
            arch = str(bytes(field.parts[field.data[0]]), "utf-8")

    writer = GGUFWriter(dst_gguf, arch=arch)

    for field in reader.fields.values():
        if field.name in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"):
            continue
        writer.add_key_value(field.name, field.contents(), field.types[0])

    writer.add_uint32(f"{arch}.attention.kk_poly_dim", poly_dim)
    writer.add_uint32(f"{arch}.attention.kk_harbor_sink", 4)
    writer.add_uint32(f"{arch}.attention.kk_fairway", 4096)
    writer.add_uint32(f"{arch}.attention.kk_beacon_slots", 64)
    writer.add_uint32(f"{arch}.attention.kk_beacon_len", 64)

    for t in reader.tensors:
        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)

    added_names = []
    for il in patched_layers:
        layer_dict = ckpt["layers"][il] if il in ckpt["layers"] else ckpt["layers"][str(il)]
        w_comp = layer_dict["kk_compress"].float().contiguous().numpy()
        w_gate = layer_dict["ocean_gate"].float().reshape(1).contiguous().numpy()
        assert w_comp.shape == (poly_dim, 64), f"Неверная форма kk_compress на слое {il}: {w_comp.shape}"
        assert w_gate.shape == (1,), f"Неверная форма ocean_gate на слое {il}: {w_gate.shape}"

        name_c = f"blk.{il}.attn_kk_compress.weight"
        name_g = f"blk.{il}.attn_ocean_gate"
        writer.add_tensor(name_c, w_comp)
        writer.add_tensor(name_g, w_gate)
        added_names.extend([name_c, name_g])

    print(f"[2/4] Запись GGUF-файла {dst_gguf}...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print("[3/4] Верификация записанного GGUF...")
    check = GGUFReader(dst_gguf, mode="r")
    present = {t.name for t in check.tensors}
    missing = [n for n in added_names if n not in present]
    assert not missing, f"Отсутствуют тензоры после записи: {missing}"

    sz_mb = os.path.getsize(dst_gguf) / (1024.0 * 1024.0)
    print(f"[4/4] Готово! {dst_gguf} ({sz_mb:.2f} МБ, всего тензоров={len(check.tensors)}, добавлено={len(added_names)})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Инжект весов KKK-Attention в GGUF модель LFM3")
    ap.add_argument("--src", default=DEFAULT_SRC, help="Путь к исходному GGUF")
    ap.add_argument("--dst", default=DEFAULT_DST, help="Путь к выходному GGUF")
    ap.add_argument("--ckpt", default=DEFAULT_PT, help="Путь к .pt чекпоинту KKK")
    args = ap.parse_args()
    inject_kkk_into_gguf(args.src, args.dst, args.ckpt)
