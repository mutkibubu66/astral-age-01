import os
import shutil

outdir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
os.makedirs(outdir, exist_ok=True)
out = os.path.join(outdir, 'entry.png')
shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'keyframes.jpg'), out)
print(out)
