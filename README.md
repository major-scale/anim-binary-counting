# A World Model That Learned Perfect Binary Arithmetic

A DreamerV3 world model, trained only to predict what it sees, watched a
binary counter and learned the carry cascade algorithm -- perfectly. When
we removed the observations entirely, it kept computing correctly. Every
transition, every episode, every ablation condition: 100%.

We investigated how it does this, and found two dynamical strategies, a
hidden 6-dimensional workspace, anticipatory preparation, and a clean
decomposition of what's architectural vs. learned.

**[Read the full writeup](WRITEUP.md)** · **[Code and reproduction](code/README.md)**

This is ongoing work by an independent researcher. If you spot errors,
have better framings, or want to collaborate, please open an issue.

License: MIT
