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

I used around 580 of my own hand gesture samples and trained the model,\
model data:
```
Samples loaded: 581
Test accuracy: 84.62%

Results by gesture:
              precision    recall  f1-score   support

        fist       0.83      0.88      0.85        33
   open_palm       0.86      0.89      0.88        28
      others       0.86      0.79      0.83        24
   thumbs_up       0.84      0.81      0.83        32

    accuracy                           0.85       117
   macro avg       0.85      0.84      0.85       117
weighted avg       0.85      0.85      0.85       117
```

# How To Run The Game
1. Download "GestureRunner-Windows.zip" from the releases and extract it.
2. Open the extracted GestureRunner folder.
3. Double-click GestureRunner.exe and make sure the _internal folder is beside it.
4. Allow camera access if windows asks for it, and make sure your camera is not being used by another app.
5. Follow the on-screen controls. Use the keyboard fallback if you prefer or the camera is not available.

# Assets and Sprites
[ITCH.IO](https://itch.io/game-assets/free/genre-platformer)

# A few additional guidance to test the game:
1. make sure the lighting is good
2. since there is an additonal gesture for "open palm" apart from the two actions "fist" for duck and "thumbs up" for jump, if you hold the open palm and check it detects it while the player is running and change the gesture to fist or thumbs up from open palm it will give you better results.

# Controls
- SPACE to start or restart
- P to pause
- M to mute background music and SFX
- DOWN ARROW/fist gesture to duck
- SPACE/thumbs up gesture to jump

# A Few Snaps!!
![start menu](public/Screenshot%202026-12-14%20220030.png)
![jump action](public/Screenshot%202026-12-14%20220353.png)
![duck action](public/Screenshot%202026-12-14%20220410.png)
![restart menu](public/Screenshot%202026-12-14%20220107.png)

# AI Disclosure
I used Codex to learn how to collect data, train and build a ML model for hand gesture, how to build a game using pygame and how to connect my gesture logic to it. I used it for learning and debugging errors when training the model or testing the game. i used it to help me crop sprites from sprite sheets, fix errors, find development environment and library version conflicts, etc. i also used to fix errors when packaging my application using pyinstaller.
