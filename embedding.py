import re
import torch
from transformers import T5Tokenizer, T5EncoderModel

MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"              

# 1) โหลด tokenizer แบบ slow + legacy
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME, legacy=True)

# 2) โหลดเฉพาะ Encoder (เหมาะกับงาน embedding)
try:
    model = T5EncoderModel.from_pretrained(MODEL_NAME)
except Exception:
    # ถ้าใช้รุ่น half encoder ให้สลับคอมเมนต์บรรทัดล่างแทน
    # model = T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_half_uniref50-enc")
    raise

# 3) ตั้งค่าอุปกรณ์
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
if device.type == "cuda":
    model = model.half()  # ลด VRAM บน GPU

# === ตัวอย่างอินพุต ===
sequence_examples = ["PRTEINO", "SEQWENCE"]

# โปรตีนของ ProtT5: เว้นวรรคตัวอักษรและแทน U/Z/O/B ด้วย X
def preprocess(seq: str) -> str:
    seq = re.sub(r"[UZOB]", "X", seq)
    # ถ้าอินพุตติดกัน ให้แยกด้วยช่องว่างทีละตัวอักษร
    if " " not in seq.strip():
        seq = " ".join(list(seq))
    return seq

sequence_examples = [preprocess(s) for s in sequence_examples]

# 4) Tokenize & ส่งเข้าโมเดล
batch = tokenizer(
    sequence_examples,
    add_special_tokens=True,
    padding=True,
    return_tensors="pt"
)
input_ids = batch["input_ids"].to(device)
attention_mask = batch["attention_mask"].to(device)

with torch.no_grad():
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    # last_hidden_state: (batch, seq_len, hidden_size=1024 สำหรับ XL)
    last_hidden = outputs.last_hidden_state

# 5) ตัด padding/special tokens ออกโดยใช้ความยาวจริงจาก attention_mask
lengths = attention_mask.sum(dim=1).tolist()  # ความยาวจริงต่อ sequence
emb_per_residue = []
for i, L in enumerate(lengths):
    # ตัดถึงความยาวจริง L (รวม special tokens แล้ว)
    # ถ้าอยากตัดเฉพาะ "ตัวอักษรกรดอะมิโนจริง" อาจเลี่ยง CLS/SEP ด้วยการคำนวณ offset ตาม tokenizer เพิ่มเอง
    emb_per_residue.append(last_hidden[i, :L].float())  # ย้ายกลับ float32 บน CPU ถ้าจะไปคำนวณต่อก็ได้

# ตัวอย่าง: per-protein embedding = mean pooling (ข้าม padding แล้ว)
# หมายเหตุ: ถ้าอยากข้าม special tokens จริงจัง ให้ระบุ index ของ special แล้ว mask ออกเอง
per_protein_embeddings = []
for i, em in enumerate(emb_per_residue):
    # em รูปทรง: (len_i, hidden)
    per_protein_embeddings.append(em.mean(dim=0))

# แสดงผลรูปทรงเพื่อยืนยัน
print(f"Batch size: {len(sequence_examples)}")
print("Per-residue embedding shapes:")
for i, em in enumerate(emb_per_residue):
    print(f"  seq[{i}]: {tuple(em.shape)}")   # เช่น (len_i, 1024)

print("Per-protein embedding shapes (mean pooled):")
for i, em in enumerate(per_protein_embeddings):
    print(f"  seq[{i}]: {tuple(em.shape)}")   # (1024,)
