"""Run distinct instructions on the same closure tree, then publish their native histories."""
from argparse import ArgumentParser
from csv import writer
from pathlib import Path

from src.data.header import CCC
from src.data.live_guest.history import FRAME, STATE, capture, activation_spans
from src.data.live_guest.wire import Op, Program, Step
from .ccc_report import codecs, ledger, observe


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    models = tuple(codecs(args.models))
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    with (out/"history.tsv").open("w") as f,(out/"returns.tsv").open("w") as g:
        table = ledger(f)
        registers = writer(g,delimiter="\t",lineterminator="\n")
        registers.writerow(("program","tick","return"))
        for label,step in (("add",Step(Op.ADD,1)),("const",Step(Op.CONST,1)),
                           ("zero",Step(Op.CONST,0))):
            program = Program(3,5,{1:Step(Op.DIFF,mask=3),2:Step(Op.SUM,mask=3),
                                   3:step,4:Step(Op.ADD,3),5:Step(Op.MUL,1)})
            for kind,code in (("in01",program.implicit()),("ex01",program.explicit())):
                name = f"{label}.{kind}"
                (out/name).write_bytes(code)
                observe(table,models,name,kind,code)
                literal = CCC()
                loaded = literal.detokenize(literal.tokenize(code,kind)).render()
                count = len(program.rows)
                stride = count*FRAME.size+STATE.size
                history = capture(kind,loaded,stride*program.ticks)
                spans = tuple(activation_spans(history,count))
                (out/f"{name}.stack").write_bytes(history)
                with (out/f"{name}.spans").open("w") as h:
                    for role,lo,hi,parents in spans:
                        print(role,lo,hi,*parents,sep="\t",file=h)
                observe(table,models,name+".stack","vm-stack",history,spans=spans)
                for t in range(program.ticks):
                    result, = STATE.unpack_from(history,(t+1)*stride-STATE.size)
                    registers.writerow((name,t,result))


if __name__=="__main__":
    main()
