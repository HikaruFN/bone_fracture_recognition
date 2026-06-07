import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import glob
from ultralytics import YOLO

# 1. Carichiamo il modello migliore (best.pt) dell'ultimo addestramento
# CAMBIA 'train-2' con il nome esatto della tua ultima cartella se è diverso!
path_modello = "runs/detect/train-5/weights/best.pt" 
model_personalizzato = YOLO(path_modello)

# 2. Prendiamo le immagini dalla cartella di test
immagini_test = glob.glob("scafoide.jpeg")

if immagini_test:
    # Prendiamo la prima immagine della lista per il test
    immagine_da_testare = immagini_test
    
    # Il modello fa la sua scommessa
    risultati = model_personalizzato(immagine_da_testare)
    
    # Mostriamo la radiografia con i rettangoli delle fratture scovate
    for r in risultati:
        im_array = r.plot()  # Disegna i box predetti
        cv2.imshow("Rilevamento Fratture", im_array)
        
        print("\n========================================================")
        print("Finestra aperta! Guarda la barra delle applicazioni di Windows.")
        print("Premi un TASTO QUALSIASI sulla tastiera per chiudere la foto.")
        print("========================================================\n")
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()
else:
    print("Errore: Non ho trovato immagini nella cartella")