import time, torch, psutil
import torchvision as tv
from torch.utils.data import DataLoader

def main():
    dev = "cuda"
    model = tv.models.efficientnet_b0(weights="DEFAULT")
    model.classifier[1] = torch.nn.Linear(1280, 7)  # tus 7 clases
    model = model.to(dev)

    # CAMBIA esta ruta por la carpeta de tus imágenes:
    ds = tv.datasets.ImageFolder(
        "C:/Users/USER/Descargas/dataset_final/train",
        transform=tv.transforms.Compose([
            tv.transforms.Grayscale(num_output_channels=3),
            tv.transforms.Resize((224, 224)),
            tv.transforms.ToTensor(),
        ]),
    )
    dl = DataLoader(ds, batch_size=32, shuffle=True, num_workers=2)

    opt = torch.optim.Adam(model.parameters(), 1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler()

    t = time.time()
    for i, (x, y) in enumerate(dl):
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda"):
            loss = loss_fn(model(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if i == 99:
            break

    seg = time.time() - t
    print(f"100 lotes: {seg:.0f} s")
    print(f"Época estimada: {seg/100*len(dl)/60:.1f} min")
    print(f"VRAM máx: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
    print(f"RAM usada: {psutil.virtual_memory().used/1e9:.1f} GB")

if __name__ == "__main__":
    main()