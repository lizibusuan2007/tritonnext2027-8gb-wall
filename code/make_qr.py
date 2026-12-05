#!/usr/bin/env python3
"""生成海报用的 DOI 二维码。

内容指向概念 DOI（永远解析到最新版），而不是某个版本号——
这样即使以后再发 v1.4，扫出来的也还是对的。
"""

from pathlib import Path

import qrcode
from qrcode.constants import ERROR_CORRECT_M

URL = "https://doi.org/10.5281/zenodo.24745887"
OUT = Path("figures/qr_doi.png")
SIZE_PX = 1200


def main():
    qr = qrcode.QRCode(
        version=None,
        error_correction=ERROR_CORRECT_M,   # 约 15% 容错，海报上够用
        box_size=20,
        border=4,                            # 静区：4 个模块，扫码必需
    )
    qr.add_data(URL)
    qr.make(fit=True)

    img = qr.make_image(fill_color=(23, 33, 46), back_color="white").convert("RGB")
    img = img.resize((SIZE_PX, SIZE_PX), resample=0)   # 最近邻，保持模块边缘锐利
    img.save(OUT)
    print(f"written: {OUT}  {img.size}  modules={qr.modules_count}")
    print(f"content: {URL}")


if __name__ == "__main__":
    main()
