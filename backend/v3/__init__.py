"""V3 MAX QUALITY: optional, local, masked generative reconstruction on top of V2 geometry.

Split in two halves so V1/V2 never import torch:
  masks.py, jobs.py   run in the app's own environment (.venv): mask modes, job bookkeeping,
                      the subprocess client.
  engine.py, worker.py run ONLY inside the isolated .venv-v3 (torch + diffusers), started on
                      explicit request as a child process. engine.py imports nothing from the app.
Contract everywhere: final = render * (1 - mask) + generated * mask, byte-identical outside the mask.
"""
