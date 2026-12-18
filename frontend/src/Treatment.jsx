// Treatment and prevention advice for the diseases found, taken word for word from the
// project's curated knowledge base (mainly Department of Agriculture Sri Lanka sources).

function Source({ source }) {
  if (!source?.name) return null;
  const label = source.name;
  return (
    <span className="source">
      Source:{' '}
      {source.url ? <a href={source.url} target="_blank" rel="noreferrer">{label}</a> : label}
    </span>
  );
}

function DiseaseAdvice({ advice, color, open }) {
  return (
    <details className="advice" open={open}>
      <summary>
        <span className="swatch swatch-lg" style={{ background: color }} />
        <span className="advice-title">
          <strong>{advice.name}</strong>
          <span className="advice-sub">{[advice.scientific_name, advice.type].filter(Boolean).join(' · ')}</span>
        </span>
      </summary>

      <div className="advice-body">
        {advice.sprays.length > 0 && (
          <>
            <h4>Recommended sprays</h4>
            <ul className="spray-list">
              {advice.sprays.map((s) => (
                <li key={s.product} className="spray">
                  <div className="spray-head">
                    <strong>{s.product}</strong>
                    {s.action && <span className="tag">{s.action}</span>}
                  </div>
                  <dl className="spray-facts">
                    {s.dosage && (<><dt>Dosage</dt><dd>{s.dosage}</dd></>)}
                    {s.interval && (<><dt>How often</dt><dd>{s.interval}</dd></>)}
                    {s.pre_harvest_interval && (<><dt>Before harvest</dt><dd>{s.pre_harvest_interval}</dd></>)}
                  </dl>
                  <Source source={s.source} />
                </li>
              ))}
            </ul>
          </>
        )}

        {advice.biological.length > 0 && (
          <>
            <h4>Biological options</h4>
            <ul className="plain-list">
              {advice.biological.map((b) => (
                <li key={b.agent}>
                  <strong>{b.agent}</strong>{b.kind ? ` (${b.kind})` : ''}
                  <Source source={b.source} />
                </li>
              ))}
            </ul>
          </>
        )}

        {advice.tips.length > 0 && (
          <>
            <h4>Spraying tips</h4>
            <ul className="bullet-list">
              {advice.tips.map((t) => <li key={t}>{t}</li>)}
            </ul>
          </>
        )}

        {advice.prevention.length > 0 && (
          <>
            <h4>Prevention</h4>
            {advice.prevention.map((p) => (
              <details key={p.category} className="prevention">
                <summary>{p.category}</summary>
                <ul className="bullet-list">
                  {p.practices.map((x) => <li key={x}>{x}</li>)}
                </ul>
              </details>
            ))}
          </>
        )}
      </div>
    </details>
  );
}

export default function Treatment({ treatment, colors }) {
  if (!treatment) return null;
  return (
    <section className="treatment">
      <p className="eyebrow">Step 3</p>
      <h3 className="treatment-title">Treatment and prevention</h3>
      <p className="treatment-intro">
        From the project's curated knowledge base, based mainly on Department of Agriculture Sri Lanka guidance.
        Always read the product label before spraying.
      </p>

      {treatment.combined.length > 0 && (
        <div className="combined">
          <strong>Treating these together</strong>
          {treatment.combined.map((n) => (
            <div key={n.topic} className="combined-note">
              <p className="combined-topic">{n.topic}</p>
              <p>{n.text}</p>
              <Source source={n.source} />
            </div>
          ))}
        </div>
      )}

      {treatment.diseases.map((a, i) => (
        <DiseaseAdvice key={a.class_name} advice={a} color={colors[a.class_name]} open={i === 0} />
      ))}
    </section>
  );
}
