"""사진 특수효과 에이전트: 선택 버튼에서 현재 콤보박스 효과 즉시 실행."""
import sys
import cv2 as cv
import numpy as np
from PyQt5.QtWidgets import QApplication,QWidget,QVBoxLayout,QHBoxLayout,QPushButton,QComboBox,QFileDialog,QLabel,QMessageBox
from PyQt5.QtGui import QImage,QPixmap
from PyQt5.QtCore import Qt

def apply_effect(img,i):
    if i==0:
        gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY).astype(np.int16)
        kernel=np.array([[-1,0,0],[0,0,0],[0,0,1]],np.float32)
        return np.clip(cv.filter2D(gray,-1,kernel)+128,0,255).astype(np.uint8)
    if i==1:return cv.stylization(img,sigma_s=60,sigma_r=0.45)
    if i in (2,3):return cv.pencilSketch(img,sigma_s=60,sigma_r=0.07,shade_factor=0.02)[i-2]
    if i==4:return cv.xphoto.oilPainting(img,10,1,cv.COLOR_BGR2Lab)
    raise ValueError("선택되지 않은 효과")

class SpecialEffect(QWidget):
    def __init__(self):
        super().__init__();self.setWindowTitle("사진 특수 효과");self.img=None;self.result=None
        layout=QVBoxLayout(self); row=QHBoxLayout();layout.addLayout(row)
        self.combo=QComboBox();self.combo.addItems(["엠보싱","카툰","연필 스케치(명암)","연필 스케치(컬러)","유화"])
        for label,handler in [("사진 읽기",self.open),("선택",self.select),("저장하기",self.save),("나가기",self.close)]:
            b=QPushButton(label);b.clicked.connect(handler);row.addWidget(b)
            if label=="사진 읽기":row.addWidget(self.combo)
        self.preview=QLabel("이미지를 열어주세요");self.preview.setAlignment(Qt.AlignCenter);layout.addWidget(self.preview);self.resize(800,520)
    def display(self,img):
        rgb=cv.cvtColor(img,cv.COLOR_GRAY2RGB if img.ndim==2 else cv.COLOR_BGR2RGB)
        h,w=rgb.shape[:2];q=QImage(rgb.data,w,h,rgb.strides[0],QImage.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(q).scaled(750,430,Qt.KeepAspectRatio))
    def open(self):
        path,_=QFileDialog.getOpenFileName(self,"사진 읽기")
        if not path:return
        img=cv.imread(path)
        if img is None: QMessageBox.warning(self,"오류","이미지를 열 수 없습니다.");return
        self.img=img;self.result=None;self.display(img)
    def select(self):
        if self.img is None: QMessageBox.warning(self,"안내","먼저 이미지를 열어주세요.");return
        # 파일 저장 없이 현재 선택 효과를 즉시 계산하고 출력
        try:self.result=apply_effect(self.img,self.combo.currentIndex());self.display(self.result)
        except Exception as e:QMessageBox.warning(self,"오류",str(e))
    def save(self):
        if self.result is None: return
        path,_=QFileDialog.getSaveFileName(self,"파일 저장","effect.png","Images (*.png *.jpg)")
        if path:cv.imwrite(path,self.result)

if __name__=="__main__":
    app=QApplication(sys.argv);w=SpecialEffect();w.show();sys.exit(app.exec_())
