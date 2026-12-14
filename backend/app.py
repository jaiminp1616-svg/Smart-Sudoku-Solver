from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import copy

from image_processor import extract_and_predict_grid
from sudoku_solver import solve_sudoku

app = FastAPI(title="Smart Sudoku Solver API", version="1.0")

# Allow frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class BoardRequest(BaseModel):
    board: List[List[int]]

@app.get("/")
def health_check():
    return {"status": "online", "message": "Smart Sudoku AI Engine Ready"}

@app.post("/api/solve-image")
async def solve_from_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        detected_board = extract_and_predict_grid(contents)
        solved_board = copy.deepcopy(detected_board)

        is_solvable = solve_sudoku(solved_board)
        return {
            "detected_board": detected_board,
            "solved_board": solved_board if is_solvable else None,
            "solvable": is_solvable,
            "message": "Puzzle solved!" if is_solvable else "Detected digits formed an invalid board. Edit misread digits below and click Re-Solve."
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.post("/api/solve-grid")
async def solve_from_grid(payload: BoardRequest):
    board_copy = copy.deepcopy(payload.board)
    is_solvable = solve_sudoku(board_copy)
    if not is_solvable:
        raise HTTPException(status_code=400, detail="No valid solution exists for this board configuration.")
    return {"solved_board": board_copy, "solvable": True}