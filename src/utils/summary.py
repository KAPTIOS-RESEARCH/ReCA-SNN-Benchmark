from torchinfo import summary

def print_model_summary(model, input_size):
    stats = summary(model, input_size=input_size, verbose=0)
    macs = stats.total_mult_adds
    flops = 2 * macs
    print(stats)
    print(f"MACs:  {macs / 1e9:.2f} GMACs")
    print(f"FLOPs: {flops / 1e9:.2f} GFLOPs")