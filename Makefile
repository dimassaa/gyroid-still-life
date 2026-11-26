PY := .venv/bin/python

.PHONY: all preview still anim audio spectrogram clean

all: still anim audio spectrogram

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

clean:
	rm -rf out/frames out/preview.png
