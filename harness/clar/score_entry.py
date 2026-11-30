"""Python 3.13 formal score boundary with explicitly named evidence extension."""
import sys
from .chat_evidence import install

def main():
    if sys.version_info[:2] != (3,13):
        raise RuntimeError('Formal CamAct evaluation requires Python 3.13')
    install()
    from harness.common.score_run import main as canonical_main
    return canonical_main()

if __name__=='__main__':
    raise SystemExit(main())
