class Registry:
    def __init__(self, name):
        self._name = name
        self._module_dict = dict()

    def register(self, name=None):
        def wrapper(module):
            key = name if name is not None else module.__name__
            if hasattr(key, 'value'):
                key = key.value
            self._module_dict[key] = module
            return module
        return wrapper

    def get(self, key):
        if hasattr(key, 'value'):
            key = key.value
            
        if key not in self._module_dict:
            # Better error message for debugging
            available = list(self._module_dict.keys())
            raise KeyError(
                f"'{key}' not found in {self._name} registry. "
                f"Available keys: {available}"
            )
        return self._module_dict[key]

def build_from_cfg(cfg, registry, **default_args):
    obj_type = cfg if isinstance(cfg, str) else cfg.get('type')
    args = {} if isinstance(cfg, str) else {k: v for k, v in cfg.items() if k != 'type'}
    args.update(default_args)
    return registry.get(obj_type)(**args)