import matplotlib.pyplot as plt
import numpy as np
from modules.preprocessing import text_to_indices, indices_to_text
from modules.bigrams import bigram_counts, log_bigram_counts
from modules.permutation import apply_permutation
from modules.decryption import mcmc_decrypt

# Load reference text - Wuthering Heights
with open("wh.txt", "r", encoding="utf-8") as f:
    reference_text = f.read()

# Preprocess reference and build log bigram table
indices_ref = text_to_indices(reference_text)
counts = bigram_counts(indices_ref)
log_bigrams = log_bigram_counts(counts)

rng = np.random.default_rng()

# Choose a short plaintext input to encrypt
with open("some_text_encrypted.txt", "r", encoding="utf-8") as f:
    cipher_text = f.read()

cipher_indices = text_to_indices(cipher_text)

# # NOTE: The following code was used earlier to encrypt the input text. It is
# # commented out here since we are now reading the ciphertext from a file.
# # Create a random key and encrypt the plaintext
# input = ("she never opened her mouth i stared she stared "
#          "also at any rate she kept her eyes on me in a "
#          "cool regardless manner exceedingly embarrassing and disagreeable")
# indices_plain = text_to_indices(input)
# key = random_perm(rng)
# cipher_indices = apply_permutation(key, indices_plain)
# cipher_text = indices_to_text(cipher_indices)

# Run MCMC decryption
best_perm, best_score, history = mcmc_decrypt(
    cipher_indices, log_bigrams, rng,
    iterations=10000,  # more iterations for bigger text
    p=0.7)

# Apply the best permutation to decrypt
decrypted_indices = apply_permutation(best_perm, cipher_indices)
decrypted_text = indices_to_text(decrypted_indices)

with open("some_text_decrypted.txt", "w", encoding="utf-8") as f:
    f.write(decrypted_text)

print("Encrypted text:", cipher_text)
print("Recovered text:", decrypted_text)
print("Best log likelihood:", best_score)

# Plot the log-likelihood over the iterations
plt.plot(history)
plt.xlabel("Iteration")
plt.ylabel("Log Likelihood")
plt.show()
