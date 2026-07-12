import numpy as np
class builSudoku:
    def __init__(self, board_play=None):
        if board_play is None:
            board_play = np.zeros((9, 9), dtype=int)

        self.board_play = board_play

        print("Original Board:")
        self.board_print(self.board_play)

        self.result_board = self.board_play.copy()

    def board_print(self, board):
        assert board.shape == (9, 9)
        assert type(board) == np.ndarray

        board_str = board.astype(str)
        row_sep = '-' * 25

        for i in range(9):
            if i % 3 == 0:
                print(row_sep)
            row = board_str[i]
            print('| ' + ' '.join(row[0:3]) + ' | ' + ' '.join(row[3:6]) + ' | ' + ' '.join(row[6:]) + ' |')
        print(row_sep)

    def roundup_to_nearest_three(self, index):
        return int(np.ceil((index + 1) / 3) * 3)

    def check_unique(self, board, row, column):
        row_values = np.unique(board[row, :])
        col_values = np.unique(board[:, column])

        row_end_pos = self.roundup_to_nearest_three(row)
        col_end_pos = self.roundup_to_nearest_three(column)

        box_values = np.unique(board[row_end_pos - 3:row_end_pos, col_end_pos - 3:col_end_pos])

        all_values = np.concatenate((row_values, col_values, box_values), axis=None)

        return np.unique(all_values)

    def fill_values(self, board, row, column):
        if board[row, column] == 0:
            existing_values = self.check_unique(board, row, column)
            potential_values = [value for value in range(1, 10) if value not in existing_values]

            if len(potential_values) == 1:
                self.setResultBoard(row, column, potential_values[0])

    def play(self):
        board = self.getResultBoard()
        if self.solve(board):
            print("Solved Board:")
        self.board_print(board)

    def solve(self, board):
        for r in range(9):
            for c in range(9):
                if board[r, c] == 0:
                    existing = self.check_unique(board, r, c)
                    for num in range(1, 10):
                        if num not in existing:
                            board[r, c] = num
                            if self.solve(board):
                                return True
                            board[r, c] = 0
                    return False
        return True

    def getBoardPlay(self):
        return self.board_play

    def getResultBoard(self):
        return self.result_board

    def setResultBoard(self, row, column, value):
        self.result_board[row, column] = value