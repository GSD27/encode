export async function analyzeImage(file) {
    const formData = new FormData();
    formData.append("file", file);

    try {
        const res = await fetch("http://localhost:8000/analyze", {
            method: "POST",
            body: formData
        });

        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.error || data.detail || "Backend Server Error");
        }

        return data;
    } catch (error) {
        console.error("API Error:", error);
        throw error;
    }
}