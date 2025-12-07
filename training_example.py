import torch
from torch.utils.data import DataLoader

from lattice_siren_inr.models.hybrid_model import LatticeSinglePatchModel
from lattice_siren_inr.data.pyqcd_dataset import PyQCDPlaquetteDataset


def main():
    # Example set of lattice sizes (T, Lx, Ly, Lz)
    lattice_shapes = [
        (16, 8, 8, 8),
        (16, 12, 12, 12),
        (16, 16, 16, 16),
    ]

    # Channels: 18 (3x3 complex matrix split into real/imag)
    in_channels = 18

    dataset = PyQCDPlaquetteDataset(
        lattice_shapes=lattice_shapes,
        beta=5.5,
        n_updates=50,
        num_samples=200,   # small for testing
        slice_t=0,
        slice_z=0,
        slice_mu=0,
    )

    # batch_size=1 so each batch can have a different (H, W)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LatticeSinglePatchModel(
        in_channels=in_channels,
        conv_out_channels=32,
        siren_hidden_features=64,
        siren_hidden_layers=3,
        head_hidden_dim=128,
        num_outputs=1,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = torch.nn.MSELoss()

    num_epochs = 5

    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        for step, (x, y) in enumerate(loader):
            x = x.to(device)  # (1, C, H, W)
            y = y.to(device)  # (1,)

            # Model expects (B, C, H, W)
            pred = model(x).squeeze(-1)  # (1,)

            loss = criterion(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch+1}/{num_epochs} - loss: {avg_loss:.6f}")


if __name__ == "__main__":
    main()
