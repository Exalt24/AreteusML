-- Made-up support messages for the VB.NET triage job.
CREATE TABLE dbo.tickets (
    id            INT IDENTITY(1,1) PRIMARY KEY,
    body          NVARCHAR(MAX) NULL,
    received_at   DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),
    intent        NVARCHAR(100) NULL,
    confidence    FLOAT NULL,
    needs_review  BIT NULL,
    classified_at DATETIME2 NULL
);
-- Only the unclassified rows are indexed, which is what the job reads.
CREATE INDEX ix_tickets_pending ON dbo.tickets (id) WHERE intent IS NULL;
GO
CREATE VIEW dbo.review_queue AS
    SELECT id, body, intent, confidence FROM dbo.tickets WHERE needs_review = 1;
GO
INSERT INTO dbo.tickets (body) VALUES
    (N'where is the new card you sent me'),
    (N'my card was swallowed by the cash machine'),
    (N'why was I charged a fee for this transfer'),
    (N'how do I change my PIN'),
    (N'I think someone else used my card'),
    (N''),
    (N'my top up has not shown in my balance'),
    (N'purple elephants enjoy quiet afternoons');
GO
