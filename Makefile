PY := .venv/bin/python

.PHONY: all preview still poster alt anim audio spectrogram passes clean

all: still poster alt anim audio spectrogram passes

preview:
	$(PY) ray.py preview

still:
	$(PY) ray.py still

poster:
	$(PY) ray.py poster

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
