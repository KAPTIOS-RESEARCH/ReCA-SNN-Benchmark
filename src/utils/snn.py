def repeat_tensor(x, n, dim = -1):
    x = x.unsqueeze(dim)
    repeat_sizes = [1] * x.dim()
    repeat_sizes[dim] = n
    return x.repeat(*repeat_sizes)
