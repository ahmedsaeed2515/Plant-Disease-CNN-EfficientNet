"""Visualization helpers for plotting training curves and sample predictions."""

import matplotlib.pyplot as plt


def plot_history(history, save_path=None):
    """Plot training and validation loss/accuracy curves."""
    if hasattr(history, 'history'):
        hist = history.history
    else:
        hist = history

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(hist.get('loss', []), label='train_loss')
    plt.plot(hist.get('val_loss', []), label='val_loss')
    plt.legend()
    plt.title('Loss')

    plt.subplot(1, 2, 2)
    plt.plot(hist.get('accuracy', []), label='train_acc')
    plt.plot(hist.get('val_accuracy', []), label='val_acc')
    plt.legend()
    plt.title('Accuracy')

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
