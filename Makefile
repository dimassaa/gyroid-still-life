PY := .venv/bin/python

.PHONY: all preview still alt anim audio spectrogram passes clean

all: still alt anim audio spectrogram passes

preview:
	$(PY) ray.py preview

still:
	$(PY) ray.py still

anim:
	$(PY) ray.py anim

audio:
	$(PY) music.py

spectrogram: audio
	$(PY) spectrogram.py

passes:
	$(PY) passes.py

clean:
	rm -rf out/frames out/preview.png
