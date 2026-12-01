"""Pure PyTorch Variational Quantum Circuit (VQC) and Hybrid QML Classifiers."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _hadamard():
    """Return 2x2 Hadamard gate matrix."""
    s = 1.0 / math.sqrt(2)
    return torch.tensor([[s, s], [s, -s]], dtype=torch.complex64)


def _ry(theta):
    """Batched RY(theta) rotation matrix of shape (B, 2, 2)."""
    half = theta * 0.5
    cos_t, sin_t = torch.cos(half), torch.sin(half)
    ry_real = torch.stack([torch.stack([cos_t, -sin_t], dim=-1), torch.stack([sin_t, cos_t], dim=-1)], dim=-2)
    return torch.complex(ry_real, torch.zeros_like(ry_real))


def _rz(phi):
    """Batched RZ(phi) rotation matrix of shape (B, 2, 2)."""
    half = phi * 0.5
    cos_p, sin_p = torch.cos(half), torch.sin(half)
    diag0 = torch.complex(cos_p, -sin_p)
    diag1 = torch.complex(cos_p, sin_p)
    zeros = torch.zeros_like(diag0)
    return torch.stack([torch.stack([diag0, zeros], dim=-1), torch.stack([zeros, diag1], dim=-1)], dim=-2)


class QuantumLayer(nn.Module):
    """Differentiable Variational Quantum Circuit layer implemented in native PyTorch."""

    def __init__(self, n_qubits=4, n_layers=2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.state_dim = 2 ** n_qubits
        self.weights = nn.Parameter(torch.randn(n_layers, n_qubits, 2) * 0.1)

        # Precompute Pauli-Z diagonal (+1 for |0>, -1 for |1>) and ring-CNOT permutations
        z_diag = [[1.0 if ((i >> k) & 1) == 0 else -1.0 for k in range(n_qubits)] for i in range(self.state_dim)]
        self.register_buffer("z_operators", torch.tensor(z_diag, dtype=torch.float32))

        cnot_perms = []
        for q in range(self.n_qubits):
            tgt = (q + 1) % self.n_qubits
            perms = [(i ^ (1 << tgt)) if ((i >> q) & 1) == 1 else i for i in range(self.state_dim)]
            cnot_perms.append(torch.tensor(perms, dtype=torch.long))
        self.register_buffer("cnot_ring_perms", torch.stack(cnot_perms, dim=0))

    def _apply_single_qubit_gate(self, state, gate, target_qubit):
        """Apply a 2x2 unitary gate to target_qubit on an N-qubit statevector batch."""
        batch_size = state.shape[0]
        shape = [batch_size] + [2] * self.n_qubits
        state_reshaped = state.view(*shape)

        target_axis = 1 + target_qubit
        perm = [ax for ax in range(len(shape)) if ax != target_axis] + [target_axis]
        state_perm = state_reshaped.permute(*perm)

        if gate.dim() == 2:
            gate = gate.unsqueeze(0).expand(batch_size, -1, -1)
        elif gate.shape[0] == 1 and batch_size > 1:
            gate = gate.expand(batch_size, -1, -1)

        prod_leading = 1
        for d in state_perm.shape[1:-1]:
            prod_leading *= d

        state_flat = state_perm.contiguous().view(batch_size, prod_leading, 2)
        new_state_perm = torch.bmm(state_flat, gate.transpose(-1, -2)).view(state_perm.shape)

        inv_perm = [0] * len(perm)
        for i, p in enumerate(perm):
            inv_perm[p] = i
        return new_state_perm.permute(*inv_perm).contiguous().view(batch_size, self.state_dim)

    def _apply_cnot(self, state, gate_index):
        """Apply precomputed ring-CNOT permutation."""
        return state[:, self.cnot_ring_perms[gate_index]]

    def forward(self, x):
        """Encode features via RY angles, run variational layers, and measure <Z_k> in [-1, 1]."""
        batch_size = x.shape[0]
        state = torch.zeros(batch_size, self.state_dim, dtype=torch.complex64, device=x.device)
        state[:, 0] = 1.0 + 0.0j

        angles = torch.tanh(x) * math.pi
        for q in range(self.n_qubits):
            state = self._apply_single_qubit_gate(state, _ry(angles[:, q]), q)

        for layer in range(self.n_layers):
            for q in range(self.n_qubits):
                state = self._apply_single_qubit_gate(state, _ry(self.weights[layer, q, 0].expand(batch_size)), q)
                state = self._apply_single_qubit_gate(state, _rz(self.weights[layer, q, 1].expand(batch_size)), q)
            for q in range(self.n_qubits):
                state = self._apply_cnot(state, q)

        probs = state.real ** 2 + state.imag ** 2
        return torch.matmul(probs, self.z_operators)


class ThermalCNNFeatureExtractor(nn.Module):
    """4-stage CNN backbone compressing 224x224x3 thermograms into n_qubits features."""

    def __init__(self, in_channels=3, n_qubits=4):
        super().__init__()
        self.n_qubits = n_qubits
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        )
        self.projection = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, n_qubits))

    def forward(self, x):
        return self.projection(self.conv_blocks(x))


class HybridCNNQuantumClassifier(nn.Module):
    """End-to-end Hybrid CNN-QML model: CNN front-end -> QuantumLayer -> MLP readout."""

    def __init__(self, in_channels=3, n_qubits=4, n_layers=2, num_classes=2):
        super().__init__()
        self.n_qubits = n_qubits
        self.feature_extractor = ThermalCNNFeatureExtractor(in_channels=in_channels, n_qubits=n_qubits)
        self.quantum_layer = QuantumLayer(n_qubits=n_qubits, n_layers=n_layers)
        self.classifier = nn.Sequential(nn.Linear(n_qubits, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, num_classes))

    def forward(self, x):
        return self.classifier(self.quantum_layer(self.feature_extractor(x)))


class HybridViTQuantumClassifier(nn.Module):
    """Hybrid ViT-QML model: ViT backbone -> linear bottleneck -> QuantumLayer -> MLP readout."""

    def __init__(self, vit_backbone=None, n_qubits=4, n_layers=2, num_classes=2, freeze_backbone=True):
        super().__init__()
        self.n_qubits = n_qubits
        if vit_backbone is None:
            from src.model import BreastCancerViT
            self.vit_backbone = BreastCancerViT(num_classes=num_classes)
        else:
            self.vit_backbone = vit_backbone

        if freeze_backbone:
            for param in self.vit_backbone.parameters():
                param.requires_grad = False

        self.feature_dim = getattr(self.vit_backbone, "feature_dim", 768)
        self.dim_reducer = nn.Sequential(
            nn.LayerNorm(self.feature_dim), nn.Dropout(0.1),
            nn.Linear(self.feature_dim, 64), nn.GELU(), nn.Linear(64, n_qubits),
        )
        self.quantum_layer = QuantumLayer(n_qubits=n_qubits, n_layers=n_layers)
        self.classifier = nn.Sequential(nn.Linear(n_qubits, 16), nn.ReLU(), nn.Linear(16, num_classes))

    def forward(self, x):
        if hasattr(self.vit_backbone, "backbone"):
            feats = self.vit_backbone.backbone(x)
        elif hasattr(self.vit_backbone, "forward_features"):
            feats = self.vit_backbone.forward_features(x)
            if hasattr(self.vit_backbone, "forward_head"):
                feats = self.vit_backbone.forward_head(feats, pre_logits=True)
        else:
            feats = self.vit_backbone(x)
        return self.classifier(self.quantum_layer(self.dim_reducer(feats)))


def build_qml_model(model_type="cnn", n_qubits=4, n_layers=2, num_classes=2, vit_weights_path=None):
    """Factory function returning either a 'cnn' or 'vit' hybrid quantum classifier."""
    kind = model_type.lower()
    if kind == "cnn":
        return HybridCNNQuantumClassifier(in_channels=3, n_qubits=n_qubits, n_layers=n_layers, num_classes=num_classes)
    if kind == "vit":
        model = HybridViTQuantumClassifier(vit_backbone=None, n_qubits=n_qubits, n_layers=n_layers, num_classes=num_classes)
        if vit_weights_path:
            chk = torch.load(vit_weights_path, map_location="cpu", weights_only=False)
            state_dict = chk.get("model_state_dict", chk) if isinstance(chk, dict) else chk
            model.vit_backbone.load_state_dict(state_dict, strict=False)
            print(f"[INFO] Loaded ViT backbone weights from {vit_weights_path}")
        return model
    raise ValueError(f"Unknown model_type '{model_type}'. Choose 'cnn' or 'vit'.")


if __name__ == "__main__":
    qlayer = QuantumLayer(n_qubits=4, n_layers=2)
    dummy_vec = torch.randn(4, 4, requires_grad=True)
    out = qlayer(dummy_vec)
    out.sum().backward()
    print(f"[TEST 1] QuantumLayer out: {out.shape} | grad ok: {dummy_vec.grad is not None}")

    cnn_qml = HybridCNNQuantumClassifier(in_channels=3, n_qubits=4, n_layers=2, num_classes=2)
    logits = cnn_qml(torch.randn(4, 3, 224, 224))
    F.cross_entropy(logits, torch.tensor([0, 1, 0, 1])).backward()
    params = sum(p.numel() for p in cnn_qml.parameters() if p.requires_grad)
    print(f"[TEST 2] HybridCNNQuantumClassifier logits: {logits.shape} | trainable params: {params:,}")
