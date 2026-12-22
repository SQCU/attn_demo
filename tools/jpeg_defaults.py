"""Print the public libjpeg Q75 4:2:0 defaults used by the file grammar.

Only marker payloads are emitted. The two dimensions are erased so every
valid input has to bind them. No input image or stored example is used.
"""
from io import BytesIO

from PIL import Image
from src.data.header import analyze_file


def main():
    file = BytesIO()
    Image.new("RGB",(8,8)).save(file,"JPEG",quality=75,subsampling=2,progressive=False,
                                optimize=False)
    doc = analyze_file(file.getvalue(),"jpeg")
    (order,),bodies = doc.layout,doc.fields
    print('"""Fixed JPEG header defaults from tools/jpeg_defaults.py."""')
    print(f'ORDER = bytes.fromhex("{order.hex()}")')
    print("BODIES = (")
    for tag, body in zip(order,bodies):
        if tag == 0xc0:
            body = body[:1]+bytes(4)+body[5:]
        h = body.hex()
        print(f"    bytes.fromhex(  # {tag:02x}")
        for i in range(0,len(h) or 1,76):
            print(f'        "{h[i:i+76]}"')
        print("    ),")
    print(")")


if __name__ == "__main__":
    main()
