"""Light gate. Committed fixtures only.

Every module here reads the committed key list and the committed
manifest. No module opens a model directory, reads a tensor header or
reads tensor bytes.
"""
