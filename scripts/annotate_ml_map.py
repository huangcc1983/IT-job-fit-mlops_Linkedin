import os
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_IMG = os.path.join(BASE_DIR, "step6_ml_algorithm_map_raw.png")
OUT_IMG = os.path.join(BASE_DIR, "step6_ml_algorithm_map_annotated.png")


def _load_cjk_font(size: int):
    candidates = [
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\NotoSansTC-VF.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple,
    outline: tuple,
    width: int = 4,
    dash: int = 12,
):
    x1, y1, x2, y2 = box
    for x in range(x1, x2, dash * 2):
        draw.line([(x, y1), (min(x + dash, x2), y1)], fill=outline, width=width)
        draw.line([(x, y2), (min(x + dash, x2), y2)], fill=outline, width=width)
    for y in range(y1, y2, dash * 2):
        draw.line([(x1, y), (x1, min(y + dash, y2))], fill=outline, width=width)
        draw.line([(x2, y), (x2, min(y + dash, y2))], fill=outline, width=width)


def main():
    if not os.path.exists(SRC_IMG):
        raise FileNotFoundError(f"找不到原始圖檔：{SRC_IMG}")

    raw = Image.open(SRC_IMG).convert("RGBA")
    w, h = raw.size

    pad = int(w * 0.025)
    legend_h = int(h * 0.09)
    canvas = Image.new("RGBA", (w + pad * 2, h + pad * 2 + legend_h), (255, 255, 255, 255))
    canvas.paste(raw, (pad, pad), raw)
    draw = ImageDraw.Draw(canvas)

    # 1. 核心主軸：SVM 節點 & Logistic Regression 節點（紅實線框）
    svm_box = (
        pad + int(w * 0.348),
        pad + int(h * 0.028),
        pad + int(w * 0.415),
        pad + int(h * 0.088),
    )
    lr_box = (
        pad + int(w * 0.252),
        pad + int(h * 0.056),
        pad + int(w * 0.338),
        pad + int(h * 0.128),
    )
    red_color = (220, 38, 38, 255)
    line_w = max(3, int(w * 0.0035))
    draw.rounded_rectangle(svm_box, radius=10, outline=red_color, width=line_w)
    draw.rounded_rectangle(lr_box, radius=10, outline=red_color, width=line_w)

    # 2. 次要延伸：Ridge/Lasso Regression 節點（藍虛線框，批次 C 年薪驅動量化）
    ridge_box = (
        pad + int(w * 0.002),
        pad + int(h * 0.205),
        pad + int(w * 0.078),
        pad + int(h * 0.285),
    )
    blue_color = (37, 99, 235, 255)
    draw_dashed_rect(draw, ridge_box, outline=blue_color, width=line_w, dash=max(8, int(w * 0.01)))

    # 3. 底部圖例說明條
    font_size = max(14, int(w * 0.016))
    font = _load_cjk_font(font_size)
    ly = h + pad + int(legend_h * 0.28)
    lx1 = pad + int(w * 0.04)

    draw.rounded_rectangle(
        [lx1, ly, lx1 + int(font_size * 1.6), ly + int(font_size * 1.1)],
        radius=4,
        outline=red_color,
        width=line_w,
    )
    draw.text(
        (lx1 + int(font_size * 2.1), ly - 2),
        "核心主軸（Supervised Classification）：LinearSVC (SVM) 正式封板模型 ／ Logistic Regression 消融基準",
        fill=(30, 41, 59, 255),
        font=font,
    )

    ly2 = ly + int(font_size * 1.55)
    draw_dashed_rect(
        draw,
        (lx1, ly2, lx1 + int(font_size * 1.6), ly2 + int(font_size * 1.1)),
        outline=blue_color,
        width=line_w,
        dash=6,
    )
    draw.text(
        (lx1 + int(font_size * 2.1), ly2 - 2),
        "次要延伸（Supervised Regression）：Ridge 回歸用於美國有效年薪子集（7,635 筆）技能溢價量化",
        fill=(30, 41, 59, 255),
        font=font,
    )

    canvas.convert("RGB").save(OUT_IMG, quality=95)
    print(f"已成功產出標註版演算法地圖：{OUT_IMG}")


if __name__ == "__main__":
    main()