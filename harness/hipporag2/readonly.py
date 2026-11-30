"""Fail closed on writes to frozen evidence; relocate constructor locks."""
import os
from pathlib import Path
import sys
from harness.hipporag2.common import fingerprint


def install(*roots):
    sys.dont_write_bytecode = True
    protected_roots = [str(p.resolve()) for p in roots]
    def inside(value):
        if not isinstance(value, (str, bytes, os.PathLike)):
            return False
        path = os.path.realpath(os.fsdecode(value))
        return any(path == protected or path.startswith(protected + os.sep) for protected in protected_roots)
    def audit(event, args):
        if event == 'open' and inside(args[0]):
            mode, flags = args[1:3]
            if (isinstance(mode,str) and any(x in mode for x in 'wax+')) or (
                    isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
                raise PermissionError('Frozen HippoRAG2 evidence is read only')
        elif event in {'os.remove','os.rmdir','os.chmod','os.chown','os.utime','os.truncate'} and inside(args[0]):
            raise PermissionError('Frozen HippoRAG2 evidence is read only')
        elif event in {'os.rename','os.link','os.symlink'} and any(inside(p) for p in args[:2]):
            raise PermissionError('Frozen HippoRAG2 evidence is read only')
        elif event == 'os.mkdir' and inside(args[0]) and not os.path.isdir(args[0]):
            raise PermissionError('Frozen HippoRAG2 evidence is read only')
        elif event == 'sqlite3.connect' and inside(args[0]):
            raise PermissionError('Frozen SQLite cache is read only')
    sys.addaudithook(audit)


def relocate_manifest_lock(session, index_root):
    # The native constructor validates an immutable manifest under an exclusive
    # FileLock. Relocate only that coordination file; validation is unchanged.
    from hipporag.utils import state_utils
    from filelock import FileLock
    directory = Path(session)/'constructor_locks'
    directory.mkdir(parents=True, exist_ok=True)
    def relocated(path, *args, **kwargs):
        resolved = Path(path).resolve()
        if resolved.is_relative_to(Path(index_root).resolve()):
            path = directory/(fingerprint(str(resolved))+'.lock')
        return FileLock(path, *args, **kwargs)
    state_utils.FileLock = relocated
