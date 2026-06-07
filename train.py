import os
# Questa riga dice a Windows di ignorare il conflitto e procedere comunque
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO

def main():
    model = YOLO("yolo26s.pt")

# Avviamo l'addestramento ad altissima precisione
    model.train(
        data="data.yaml",
        epochs=120,             
        imgsz=800,             # Manteniamo la risoluzione alta per i dettagli
        optimizer="SGD",       # <--- CAMBIO COMPLETO: Molto più preciso e stabile di AdamW
        box=15.0,              # <--- PUNIZIONE DOPPIA: Forza la precisione millimetrica del riquadro
        dfl=3.0,               # <--- BORDI NETTI: Forza il modello a essere sicuro sui confini ossei
        lr0=0.01,              # Tasso di apprendimento iniziale ideale per SGD
        mosaic=0.0,            # Disattivato per non distruggere l'anatomia
        mixup=0.0,             # Disattivato
        device=0               # <--- CAMBIA DA "cpu" A 0 (0 significa prima scheda video NVIDIA)
    )

if __name__ == '__main__':
    main()