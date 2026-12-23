import re
import torch


class MathCharTokenizer:
    """Deterministic symbol-precise tokenizer for symbolic mathematics with Sleep macro tokens.

    Avoids BPE digit-merging artifacts so arithmetic carries, parentheses,
    variables, and invented operators remain exact at every character position,
    while allowing Wake-Sleep discovered abstractions (<M0>..<M15>) to occupy
    single atomic tokens.
    """

    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    ANS_TOKEN = "<ANS>"
    UNK_TOKEN = "<UNK>"

    _MACRO_RE = re.compile(r"(<M\d+>)")

    def __init__(self, num_macro_tokens: int = 16):
        specials = [
            self.PAD_TOKEN,
            self.BOS_TOKEN,
            self.EOS_TOKEN,
            self.ANS_TOKEN,
            self.UNK_TOKEN,
        ]
        chars = list(
            "0123456789"
            "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            " +-*/^=()[]{},.:;_?!<>|&%~'\n"
        )
        self.num_macro_tokens = max(0, num_macro_tokens)
        macros = [f"<M{i}>" for i in range(self.num_macro_tokens)]
        self.vocab = specials + chars + macros
        self.stoi = {tok: i for i, tok in enumerate(self.vocab)}
        self.itos = {i: tok for i, tok in enumerate(self.vocab)}

        self.pad_id = self.stoi[self.PAD_TOKEN]
        self.bos_id = self.stoi[self.BOS_TOKEN]
        self.eos_id = self.stoi[self.EOS_TOKEN]
        self.ans_id = self.stoi[self.ANS_TOKEN]
        self.unk_id = self.stoi[self.UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def macro_token(self, index: int) -> str:
        if 0 <= index < self.num_macro_tokens:
            return f"<M{index}>"
        return f"LEMMA_{index}"

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.bos_id] if add_bos else []
        if self.num_macro_tokens > 0 and "<M" in text:
            for part in self._MACRO_RE.split(text):
                if not part:
                    continue
                if part in self.stoi:
                    ids.append(self.stoi[part])
                else:
                    for ch in part:
                        ids.append(self.stoi.get(ch, self.unk_id))
        else:
            for ch in text:
                ids.append(self.stoi.get(ch, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_qa(self, prompt: str, answer: str) -> tuple[list[int], list[int]]:
        """Encode '<BOS>{prompt}<ANS>{answer}<EOS>' and loss-masked targets (ignore prompt)."""
        p_ids = [self.bos_id] + self.encode(prompt) + [self.ans_id]
        a_ids = self.encode(answer) + [self.eos_id]
        full = p_ids + a_ids
        inputs = full[:-1]
        targets = full[1:]
        prompt_pred_len = len(p_ids) - 1
        masked_targets = [-100] * prompt_pred_len + targets[prompt_pred_len:]
        return inputs, masked_targets

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        special_ids = {self.pad_id, self.bos_id, self.eos_id, self.ans_id, self.unk_id}
        out = []
        for idx in ids:
            if skip_special and idx in special_ids:
                if idx == self.eos_id:
                    break
                continue
            out.append(self.itos.get(int(idx), ""))
        return "".join(out)

    def collate_batch(
        self, pairs: list[tuple[str, str]], max_len: int = 256
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.encode_qa(p, a) for p, a in pairs]
        batch_max = min(max_len, max(len(x[0]) for x in encoded))
        bsz = len(encoded)
        x_t = torch.full((bsz, batch_max), self.pad_id, dtype=torch.long)
        y_t = torch.full((bsz, batch_max), -100, dtype=torch.long)
        for i, (inp, tgt) in enumerate(encoded):
            n = min(len(inp), batch_max)
            x_t[i, :n] = torch.tensor(inp[:n], dtype=torch.long)
            y_t[i, :n] = torch.tensor(tgt[:n], dtype=torch.long)
        return x_t, y_t
