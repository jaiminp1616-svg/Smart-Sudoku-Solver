const API_BASE = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
  ? "http://127.0.0.1:8000"
  : "https://smart-sudoku-solver.onrender.com";

const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const dropContent = document.getElementById("dropContent");
const previewImg = document.getElementById("previewImg");
const solveBtn = document.getElementById("solveBtn");
const resetBtn = document.getElementById("resetBtn");
const reSolveBtn = document.getElementById("reSolveBtn");
const statusBox = document.getElementById("statusBox");
const sudokuBoard = document.getElementById("sudokuBoard");

let selectedFile = null;

// Initialize 9x9 Grid Inputs
function initGrid() {
    sudokuBoard.innerHTML = "";
    for (let i = 0; i < 81; i++) {
        const input = document.createElement("input");
        input.type = "text";
        input.maxLength = 1;
        input.className = "cell";
        input.dataset.index = i;

        input.addEventListener("input", (e) => {
            const val = e.target.value.replace(/[^1-9]/g, "");
            e.target.value = val;
            e.target.className = val ? "cell detected-digit" : "cell";
        });

        sudokuBoard.appendChild(input);
    }
}

function showStatus(message, type) {
    statusBox.textContent = message;
    statusBox.className = `status-box status-${type}`;
    statusBox.classList.remove("hidden");
}

function renderBoards(detected, solved) {
    const cells = document.querySelectorAll(".cell");
    for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 9; c++) {
            const idx = r * 9 + c;
            const origVal = detected[r][c];
            const finalVal = solved ? solved[r][c] : origVal;

            cells[idx].value = finalVal !== 0 ? finalVal : "";
            cells[idx].className = "cell";

            if (origVal !== 0) {
                cells[idx].classList.add("detected-digit");
            } else if (finalVal !== 0) {
                cells[idx].classList.add("solved-digit");
            }
        }
    }
}

function getCurrentGrid() {
    const cells = document.querySelectorAll(".cell");
    const board = [];
    for (let r = 0; r < 9; r++) {
        const row = [];
        for (let c = 0; c < 9; c++) {
            const val = parseInt(cells[r * 9 + c].value) || 0;
            row.push(val);
        }
        board.push(row);
    }
    return board;
}

// File Handling
function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) {
        showStatus("Please upload a valid image file.", "error");
        return;
    }
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImg.src = e.target.result;
        previewImg.classList.remove("hidden");
        dropContent.classList.add("hidden");
        solveBtn.disabled = false;
        statusBox.classList.add("hidden");
    };
    reader.readAsDataURL(file);
}

dropZone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    handleFile(e.dataTransfer.files[0]);
});

// Upload & Solve API Call
solveBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    solveBtn.disabled = true;
    showStatus("Scanning grid & running CNN inference...", "loading");

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
        const res = await fetch(`${API_BASE}/api/solve-image`, {
            method: "POST",
            body: formData
        });
        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.detail || "Failed to process image.");
        }

        renderBoards(data.detected_board, data.solved_board);
        showStatus(data.message, data.solvable ? "success" : "error");
    } catch (err) {
        showStatus(err.message, "error");
    } finally {
        solveBtn.disabled = false;
    }
});

// Manual Re-Solve API Call
reSolveBtn.addEventListener("click", async () => {
    const currentBoard = getCurrentGrid();
    showStatus("Computing solution from edited matrix...", "loading");

    try {
        const res = await fetch(`${API_BASE}/api/solve-grid`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ board: currentBoard })
        });
        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.detail || "Invalid Sudoku configuration.");
        }

        renderBoards(currentBoard, data.solved_board);
        showStatus("Matrix solved successfully!", "success");
    } catch (err) {
        showStatus(err.message, "error");
    }
});

// Reset Everything
resetBtn.addEventListener("click", () => {
    selectedFile = null;
    fileInput.value = "";
    previewImg.classList.add("hidden");
    dropContent.classList.remove("hidden");
    solveBtn.disabled = true;
    statusBox.classList.add("hidden");
    initGrid();
});

initGrid();