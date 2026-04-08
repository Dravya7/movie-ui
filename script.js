document.addEventListener('DOMContentLoaded', () => {
    const plotInput = document.getElementById('plotInput');
    const predictBtn = document.getElementById('predictBtn');
    const resultCard = document.getElementById('resultCard');
    const genreResult = document.getElementById('genreResult');

    // ── Point to the local FastAPI server ──────────────────────────
    const API_URL = 'http://127.0.0.1:8000';
    // ───────────────────────────────────────────────────────────────

    predictBtn.addEventListener('click', async () => {
        const plot = plotInput.value.trim();

        if (!plot) {
            alert('Please enter a movie plot.');
            return;
        }

        // Loading state
        predictBtn.disabled = true;
        predictBtn.classList.add('loading');
        predictBtn.innerHTML = '<span class="spinner"></span> Predicting...';
        resultCard.classList.add('hidden');

        try {
            const response = await fetch(`${API_URL}/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ plot: plot })
            });

            if (!response.ok) {
                throw new Error(`Error: ${response.status}`);
            }

            const data = await response.json();

            let genre = data.genre;
            if (Array.isArray(genre)) {
                genre = genre.join(', ');
            }

            genreResult.textContent = genre || 'Unknown Genre';
            resultCard.classList.remove('hidden');

        } catch (error) {
            console.error('Error fetching prediction:', error);
            alert('Failed to fetch prediction. Make sure the API server (app.py) is running.');
        } finally {
            predictBtn.disabled = false;
            predictBtn.classList.remove('loading');
            predictBtn.textContent = 'Predict Genre';
        }
    });
});
