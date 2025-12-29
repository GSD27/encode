export default function Chat({ history }) {
    // We only show the assistant's advice as a centered insight
    return (
        <div className="co-pilot-stream">
            {history.map((msg, i) => (
                msg.role === 'assistant' && (
                    <div key={i} className="message assistant fade-in">
                        <div className="content">
                            {msg.content.split('\n').map((line, j) => {
                                // Better line rendering for "Verdict" styles
                                if (line.startsWith('###')) {
                                    return <h3 key={j}>{line.replace('###', '').trim()}</h3>;
                                }

                                const formattedLine = line.split(/(\*\*.*?\*\*)/g).map((part, k) => {
                                    if (part.startsWith('**') && part.endsWith('**')) {
                                        return <strong key={k}>{part.slice(2, -2)}</strong>;
                                    }
                                    return part;
                                });

                                return (
                                    <p key={j} style={{ marginBottom: line.trim() === '' ? '1.2rem' : '0.6rem' }}>
                                        {formattedLine}
                                    </p>
                                );
                            })}
                        </div>
                    </div>
                )
            ))}
        </div>
    );
}