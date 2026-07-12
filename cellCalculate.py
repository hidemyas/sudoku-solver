class cellCalculate:
    def __init__(self,mask,count):
        self.mask = mask
        self.count = count
        height, width = mask.shape

        self.cell_h = height // count
        self.cell_w = width // count

        self.cells = []
        self.cellsData = []

    def setCells(self,cells):
        self.cells = cells

    def calculateCells(self):
        for i in range(self.count):
            row_cells = []
            for j in range(self.count):
                startY = (i * (self.cell_h))
                endY = (i + 1) * self.cell_h
                startX = j * self.cell_w +5
                endX = (j + 1) * self.cell_w

                cell = self.mask[startY:endY, startX:endX]

                margin = 3
                clean_cell = cell[margin:self.cell_h - margin, margin:self.cell_w - margin]

                row_cells.append(clean_cell)
                self.addCell(clean_cell)

            self.cells.append(row_cells)

        return self.cells

    def calculateLocationCell(self,index):
        cell = []
        start = (index % 3) * 3
        for i in range((index // 3) * 3, ((index // 3) * 3) + 3):
            for j in range(start, start + 3):
                cell.append([i, j])
        return cell

    def showCells(self,index):
        cell_images = []
        location = self.calculateLocationCell(index)
        for loc in location:
            cell_images.append(self.cells[loc[0]][loc[1]])
        return cell_images

    def getSudoku(self,index):
        return self.showCells(index)

    def getCells(self):
        return self.cells
    def getCellsData(self):
        return self.cellsData
    def addCell(self,cell):
        self.cellsData.append(cell)