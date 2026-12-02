"""Token whitelist for compact JSON weight objects from the pinned Qwen tokenizer."""


class WeightJsonConstraint:
    def __init__(self, tokenizer, eos_token_ids, *, max_features, max_weight):
        self.eos_token_ids = ([eos_token_ids] if isinstance(eos_token_ids, int)
                              else list(eos_token_ids))
        self.max_features = max_features
        self.weights = frozenset(str(weight) for weight in range(1, max_weight + 1))
        characters = frozenset('{}":,0123456789')
        special_ids = set(tokenizer.all_special_ids) | set(self.eos_token_ids)
        # Qwen's byte-level vocabulary represents these ASCII characters literally.
        candidates = [token_id for piece, token_id in tokenizer.get_vocab().items()
                      if piece and characters.issuperset(piece) and token_id not in special_ids]
        decoded = tokenizer.batch_decode([[token_id] for token_id in candidates],
                                         skip_special_tokens=True, clean_up_tokenization_spaces=False)
        self.pieces = {token_id: piece for token_id, piece in zip(candidates, decoded, strict=True)
                       if piece and characters.issuperset(piece)}
        if not self.eos_token_ids or not characters.issubset(self.pieces.values()):
            raise ValueError('Tokenizer must support EOS and each compact JSON character')

    def for_features(self, features):
        """Return a callback over just the generated tokens for one feature table."""
        keys = frozenset(f'"{feature_id}"' for feature_id in features)
        if not keys:
            raise ValueError('A constrained object requires at least one feature ID')

        def allowed_next_tokens(token_ids):
            prefix = ''.join(self.pieces[token_id] for token_id in token_ids)
            if prefix.endswith('}'):
                return self.eos_token_ids if self._can_complete(prefix, keys) else []
            return [token_id for token_id, piece in self.pieces.items()
                    if self._can_complete(prefix + piece, keys)]

        return allowed_next_tokens

    def _can_complete(self, text, keys):
        """Accept complete objects and prefixes that can still finish as valid objects."""
        if not text.startswith('{'):
            return not text
        remaining = text[1:]
        used = set()
        while len(used) < self.max_features:
            key, colon, after_colon = remaining.partition(':')
            if not colon:
                return any(candidate.startswith(key) for candidate in keys - used)
            if key not in keys or key in used:
                return False
            if not after_colon:
                return True
            if after_colon[0] not in self.weights:
                return False
            used.add(key)
            delimiter = after_colon[1:2]
            if not delimiter:
                return True
            if delimiter == '}':
                return len(after_colon) == 2
            if delimiter != ',':
                return False
            remaining = after_colon[2:]
        return False
