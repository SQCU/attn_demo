"""Small interpretable spellings of the three reference objectives."""
from argparse import ArgumentParser
from csv import writer
from pathlib import Path

from src.data.header import LeafTokenizer, land_message
from .ccc_report import codecs


TEXT = ("tokenizers","semiconductromagnetusercontent","Token","NASA","GaN","WiFi",
        "MERCHANTABILITY","MERCHANTABILITYq","a== b","It's 12345","1234567",
        "  a  b\tc\n\n","⟨𐐷 日本人 한글 🤖⟩","déjà vu","de\u0301ja\u0300 vu",
        "«‘quote’» \ue000 \ufdd0","a\0b","")


def words(model,ids):
    def show(x):
        word = model.pieces[x]
        if model.marked:
            for b,name in enumerate(("^","$","↑","⇪","ESC"),245):
                word = word.replace(bytes([b]),name.encode())
        return repr(word.decode("utf8","backslashreplace"))
    return " ".join(map(show,ids))


def messages(stream,models):
    table = writer(stream,delimiter="\t",lineterminator="\n")
    table.writerow(("string","method","ids","exact_text","pieces","ctok_message_count",
                    "ctok_content_pieces"))
    for text in TEXT:
        for codec in models:
            model = codec.leaf
            ids = model.encode_text(text)
            count,oracle = "","-"
            if model.marked:
                count,tokens = land_message(text,"3.0" if model.method=="land" else "4.7")
                oracle = repr(tokens)
            table.writerow((repr(text),model.method,len(ids),int(model.decode_text(ids)==text),
                            words(model,ids),count,oracle))


def paths(stream):
    table = writer(stream,delimiter="\t",lineterminator="\n")
    table.writerow(("string","method","dictionary_after_bytes","log_scores_after_bytes",
                    "selected","occurrence_increases"))
    atoms = LeafTokenizer().pieces
    for data,extra in ((b"ab",(b"ab",b"bc")),(b"abc",(b"ab",b"bc")),
                       (b"abcde",(b"ab",b"cde",b"abc",b"de"))):
        for method in ("mingram","pathpiece"):
            weights = (0.,)*len(extra)
            for trial in (weights,(-5.,-1.)) if method=="mingram" and len(extra)==2 else (weights,):
                model = LeafTokenizer(method,atoms+extra,(-8.,)*256+trial)
                inc = model.census([data],increases=True)[256:] if method=="pathpiece" else "-"
                table.writerow((data.decode(),method,repr(extra),trial,
                                words(model,model.encode(data)),inc))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"strings.tsv").open("w") as f:
        messages(f,tuple(codecs(args.models)))
    with (args.output/"paths.tsv").open("w") as f:
        paths(f)


if __name__=="__main__":
    main()
