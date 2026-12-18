import shutil
from pathlib import Path

ROOT = Path("/kaggle/working/yolov5/models")

common_py = ROOT / "common.py"
yolo_py = ROOT / "yolo.py"
yaml_file = ROOT / "yolov5s.yaml"

# =====================================================
# 1. 初回のみバックアップ作成
# =====================================================

for src, bak in [
    (common_py, ROOT / "common.py.before_aspp"),
    (yolo_py, ROOT / "yolo.py.before_aspp"),
    (yaml_file, ROOT / "yolov5s.yaml.before_aspp"),
]:
    if not bak.exists():
        shutil.copy(src, bak)
        print(f"[BACKUP CREATED] {bak.name}")
    else:
        print(f"[BACKUP EXISTS ] {bak.name}")

# =====================================================
# 2. common.py へ ASPP追加
# =====================================================

text = common_py.read_text()

if "class ASPP(" not in text:

    aspp_code = """

class ASPP(nn.Module):

    def __init__(
        self,
        c1,
        c2,
        rates=(1, 6, 12, 18),
    ):
        super().__init__()

        hidden = c2 // len(rates)

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        c1,
                        hidden,
                        kernel_size=3,
                        padding=r,
                        dilation=r,
                        bias=False,
                    ),
                    nn.BatchNorm2d(hidden),
                    nn.SiLU(),
                )
                for r in rates
            ]
        )

        self.project = Conv(
            hidden * len(rates),
            c2,
            1,
            1,
        )

    def forward(self, x):

        x = torch.cat(
            [b(x) for b in self.branches],
            dim=1,
        )

        return self.project(x)

"""

    text += aspp_code
    common_py.write_text(text)
    print("[OK] ASPP class added")

else:
    print("[SKIP] ASPP class already exists")

# =====================================================
# 3. parse_model 修正
# =====================================================

text = yolo_py.read_text()

old = "SPP, SPPF, DWConv"
new = "SPP, SPPF, ASPP, DWConv"

if new not in text:
    text = text.replace(old, new)
    yolo_py.write_text(text)
    print("[OK] parse_model updated")
else:
    print("[SKIP] parse_model already updated")

# =====================================================
# 4. yaml修正（ASPP重複防止）
# =====================================================

yaml_text = yaml_file.read_text()

lines = yaml_text.splitlines()

new_lines = []
aspp_found = False

for line in lines:

    if "ASPP" in line:
        if aspp_found:
            continue
        aspp_found = True

    new_lines.append(line)

yaml_text = "\n".join(new_lines)

target = "[-1, 1, SPPF, [1024, 5]],  # 9"

if "ASPP" not in yaml_text:

    yaml_text = yaml_text.replace(
        target,
        target + "\n   [-1, 1, ASPP, [1024]],       # 10"
    )

yaml_file.write_text(yaml_text)

print("[OK] yaml updated")

# =====================================================
# 5. 確認
# =====================================================

yaml_text = yaml_file.read_text()

print()
print("========== CHECK ==========")
print("ASPP count in yaml :", yaml_text.count("ASPP"))
print("ASPP class exists  :", "class ASPP(" in common_py.read_text())
print(
    "parse_model fixed  :",
    "SPP, SPPF, ASPP, DWConv" in yolo_py.read_text()
)
print("===========================")