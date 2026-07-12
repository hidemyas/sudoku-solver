from detectRectangle import detectRectangle
from cellCalculate import cellCalculate
from predictNumber import predictNumber
from buildSudoku import builSudoku
import numpy as np
import cv2

def main():
    image_path = "images/example_3.jpg"
    myImage = detectRectangle(image_path)
    myImage.detectIzgara()

    sudoku_izgara = myImage.straightenIzgara()
    izgara_cells=cellCalculate(sudoku_izgara,count=9)
    izgara_cells.calculateCells()
    cells = izgara_cells.cellsData

    # print(len(cells))

    model = predictNumber()
    sudoku_board =[]
    for index,cell in enumerate(cells):
        # cv2.imwrite(f'custom/export_example_2_{index}.png',cell)
        # print(cell)
        tahmin =model.predictImage(cell,index)
        # print(index," İçin Tahmin ::> ",tahmin)
        # print(f"[INFO]   hücresi için tahmin", tahmin)
        sudoku_board.append(tahmin)
    sudoku_board = np.array(sudoku_board,dtype=int).reshape(9,9)
    # print(sudoku_board.reshape(9,9))

    play_sudoku = builSudoku(sudoku_board).play()

    cv2.imshow("ızgara", sudoku_izgara)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()