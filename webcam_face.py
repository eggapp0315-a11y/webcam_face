import cv2

def main():
    # 1. 載入人臉偵測模型（請確保 face.xml 跟此檔案在同個資料夾）
    face_cascade = cv2.CascadeClassifier('face.xml')
    
    # 如果找不到模型檔案，跳出警告
    if face_cascade.empty():
        print("❌ 找不到 face.xml 模型檔案，請確認檔案位置！")
        return

    # 2. 開啟視訊鏡頭 (0 代表預設的第一個攝影機)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ 無法開啟視訊鏡頭")
        return

    print("=========================================")
    print("      📸 OpenCV 視訊人臉偵測啟動 📸      ")
    print("=========================================")
    print(" 💡 鍵盤控制：")
    print(" 【 c 】：切換一般模式 / 負片特效")
    print(" 【 q 】：離開程式")
    print("-----------------------------------------")

    effect_on = False  # 控制是否開啟濾鏡特效的開關

    # 3. 進入即時影像處理無窮迴圈
    while True:
        # 讀取當前這一影格 (Frame) 的影像               
        ret, frame = cap.read()
        if not ret:
            print("無法接收影像，正在結束...")
            break

        # 將影像轉為灰階（人臉辨識在灰階下速度較快、較精準）
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 偵測人臉 (參數代表：每次縮小圖像比例、需要被偵測幾次才算合格、最小臉部尺寸)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        # 在畫面上用綠色方框標註偵測到的每張臉
        # (x, y) 是方框左上角座標，(w, h) 是寬度與高度
        for (x, y, w, h) in faces:
            # cv2.rectangle 參數：(畫布, 左上點, 右下點, 顏色BGR, 線條粗細)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

        # 4. 如果濾鏡開關打開，進行「負片特效」影像處理 (255 減去原本顏色)
        if effect_on:
            frame = cv2.bitwise_not(frame)
            # 在畫面上補個提示文字
            cv2.putText(frame, "EFFECT: ON", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # 5. 顯示結果視窗
        cv2.imshow('OpenCV Live Camera', frame)

        # 6. 偵測鍵盤按鍵事件 (等待 1 毫秒)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):    # 按下 q 離開
            break
        elif key == ord('c'):  # 按下 c 切換特效開關
            effect_on = not effect_on
            print(f"🎬 特效切換: {'開啟' if effect_on else '關閉'}")

    # 7. 釋放攝影機並關閉所有 OpenCV 視窗
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()