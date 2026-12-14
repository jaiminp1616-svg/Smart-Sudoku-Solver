# Neural Sudoku — AI Vision & Backtracking Solver

An end-to-end Sudoku solver web application that reads a puzzle from an image using **OpenCV**, classifies digits (`1`–`9`) with a **Convolutional Neural Network (CNN)** trained in Google Colab, solves the 9x9 matrix via **backtracking**, and serves results through a **FastAPI** backend to a futuristic web UI.

## Features
- **Optical Grid Extraction:** Detects the 9x9 Sudoku boundary and applies a perspective warp to normalize cells.
- **CNN Digit Recognition:** Classifies extracted cell digits using a trained Keras model (`digit_cnn.keras`) with manual cell editing and re-solve support in the UI.
- **FastAPI Backend:** Exposes `/api/solve-image` for uploaded images and `/api/solve-grid` for manual or corrected boards.
- **Futuristic Web Frontend:** Drag-and-drop upload, live status feedback, and color-coded detected vs. solved cells.

## Project Structure
```text
Smart-Sudoku-Solver/
├── .gitignore
├── README.md
├── model_training/
│   └── train_digit_cnn.ipynb
├── backend/
│   ├── app.py
│   ├── image_processor.py
│   ├── sudoku_solver.py
│   ├── requirements.txt
│   └── models/
│       └── digit_cnn.keras
└── frontend/
    ├── index.html
    ├── style.css
    └── script.js