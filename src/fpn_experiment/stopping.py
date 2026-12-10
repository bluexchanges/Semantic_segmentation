import copy
import math


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        if patience <= 0 or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("Invalid early-stopping configuration")
        self.state = dict(patience=patience, min_delta=min_delta, best_epoch=None,
                          best_miou=None, significant_best=None, bad_epochs=0)

    def update(self, *, epoch, val_miou):
        value = float(val_miou)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Validation mIoU must be finite in [0,1]")
        state = self.state
        save = state["best_miou"] is None or value > state["best_miou"]
        if save:
            state["best_miou"], state["best_epoch"] = value, int(epoch)
        if state["significant_best"] is None or value > state["significant_best"] + state["min_delta"]:
            state["significant_best"], state["bad_epochs"] = value, 0
        else:
            state["bad_epochs"] += 1
        return dict(save_best=save, should_stop=state["bad_epochs"] >= state["patience"])

    def state_dict(self):
        return copy.deepcopy(self.state)

    def load_state_dict(self, state):
        if (state["patience"], state["min_delta"]) != (self.state["patience"], self.state["min_delta"]):
            raise ValueError("Early-stopping configuration changed")
        self.state = copy.deepcopy(state)
