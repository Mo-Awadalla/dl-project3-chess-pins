import torch

from chesspins import data
from chesspins.model import PinTransformer, losses
from chesspins.train import batch_schedule, metrics, train

CFG = {
    "model": {"d": 16, "layers": 1, "heads": 2},
    "steps": 6, "batch_pairs": 4, "eval_every": 3, "lr": 1e-3, "warmup": 2,
    "weight_decay": 0.01, "threads": 1,
}


def write_data(tmp_path):
    import json

    for split, n in (("train", 20), ("val", 10)):
        pairs = data.generate_split(split, n, 0, set())
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    return CFG | {"data_dir": str(tmp_path)}


def test_arms_share_init_and_batches_and_runs_repeat(tmp_path):
    cfg = write_data(tmp_path)
    base, base_state = train(cfg, 20, 0.0, 5, log=lambda _: None)
    again, again_state = train(cfg, 20, 0.0, 5, log=lambda _: None)
    aux, aux_state = train(cfg, 20, 1.0, 5, log=lambda _: None)
    for key in ("init_sha", "batch_sha", "params", "epochs"):
        assert base[key] == aux[key]
    assert base["curve"] == again["curve"]
    assert all(torch.equal(base_state[k], again_state[k]) for k in base_state)
    assert any(not torch.equal(base_state[k], aux_state[k]) for k in base_state)


def test_schedule_covers_every_pair_once_per_epoch():
    s = batch_schedule(12, 6, 4, seed=0).view(-1)
    assert sorted(s[:12].tolist()) == sorted(s[12:].tolist()) == list(range(12))


def test_zero_weight_sends_no_board_gradient_and_loss_weights_changed_squares():
    torch.manual_seed(0)
    model = PinTransformer(16, 1, 2)
    board = torch.zeros(1, 64, dtype=torch.long)
    after = board.clone()
    after[0, 3] = 4
    legal, board_logits = model(board, torch.zeros(1, 4, dtype=torch.long))
    legal_loss, board_loss = losses(legal, board_logits, board, after, torch.ones(1))
    (legal_loss + 0.0 * board_loss).backward()
    assert model.board_head.weight.grad.abs().sum() == 0
    copying = torch.nn.functional.one_hot(board, 13).float() * 100
    _, copy_loss = losses(legal, copying, board, after, torch.ones(1))
    assert torch.isclose(copy_loss, torch.tensor(50.0))


def test_metrics_on_a_hand_worked_case():
    # Pair 1 fully right, pair 2 says legal twice, pair 3 says illegal twice.
    logits = torch.tensor([[-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0]])
    board = torch.zeros(3, 2, 64, dtype=torch.long)
    after = board.clone()
    after[..., 0] = 1
    label = torch.tensor([[0.0, 1.0]] * 3)
    m = metrics(logits, board, {"board": board, "after": after, "label": label})
    expected = {"pair_acc": 1 / 3, "acc": 4 / 6, "false_legal": 1 / 3, "false_illegal": 1 / 3,
                "board_exact": 0.0, "board_changed": 0.0}
    assert all(abs(m[k] - v) < 1e-6 for k, v in expected.items())
