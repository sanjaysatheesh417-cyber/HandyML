# HANDYML
*A simple runner game where you can control the actions using hand gesture.*

# What It Does
It has a trained ML model to identify three hand gestures (open palm, fist and thumbs up) of which 
you can control the character moves, "jump" using "thumbs up", "duck" using "fist". It also has a fallback to use the keyboard.

# Tech Stack
- Python
- Mediapipe
- OpenCV
- Joblib
- pygame
- scikitlearn

# How It Was Made
I usually make standard CRUD apps but i wanted to get into ML for a change, so i got influence from a project i saw on the internet and started making a hand gesture recognition model, i collected my own samples using my hands with opencv and mediapipe and trained a model to recognize thumbs up, open palm and fist. Then when i wanted to do something with it, I discovered that i can control game controls, so it was my first time making an game too. So I made a simple runner game using pygame ,added sprites from itch.io and mapped the gestures to two controls duck and jump. The main issue for me was cropping sprites from sprite sheets ,even the ML part didnt take much time. searching suitable sprites for my game, cropping them right, aligning them and adding music and SFX certainly took time.

# How To Run The Game


# Assets and Sprites
[ITCH.IO](https://itch.io/game-assets/free/genre-platformer)

