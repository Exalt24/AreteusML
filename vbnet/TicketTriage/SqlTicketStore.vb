Imports System.Data
Imports Microsoft.Data.SqlClient

Public Class SqlTicketStore
    Implements ITicketStore

    Private ReadOnly _connectionString As String

    Public Sub New(connectionString As String)
        _connectionString = connectionString
    End Sub

    Public Async Function PendingAsync(afterId As Integer, count As Integer) As Task(Of List(Of Ticket)) Implements ITicketStore.PendingAsync
        Const sql = "SELECT TOP (@count) id, body FROM dbo.tickets WHERE intent IS NULL AND id > @after ORDER BY id"
        Dim tickets As New List(Of Ticket)()
        Using connection As New SqlConnection(_connectionString), command As New SqlCommand(sql, connection)
            command.Parameters.Add("@count", SqlDbType.Int).Value = count
            command.Parameters.Add("@after", SqlDbType.Int).Value = afterId
            Await connection.OpenAsync()
            Using reader = Await command.ExecuteReaderAsync()
                While Await reader.ReadAsync()
                    tickets.Add(New Ticket With {.Id = reader.GetInt32(0), .Body = If(reader.IsDBNull(1), "", reader.GetString(1))})
                End While
            End Using
        End Using
        Return tickets
    End Function

    ''' <summary>One transaction per batch. A ticket already classified by another run is left as it is.</summary>
    Public Async Function SaveAsync(results As IReadOnlyList(Of TicketResult)) As Task(Of Integer) Implements ITicketStore.SaveAsync
        Const sql = "UPDATE dbo.tickets SET intent = @intent, confidence = @confidence, needs_review = @review, " &
                    "classified_at = SYSUTCDATETIME() WHERE id = @id AND intent IS NULL"
        Dim changed = 0
        Using connection As New SqlConnection(_connectionString)
            Await connection.OpenAsync()
            Using transaction = connection.BeginTransaction()
                For Each result In results
                    Using command As New SqlCommand(sql, connection, transaction)
                        command.Parameters.Add("@intent", SqlDbType.NVarChar, 100).Value = result.Intent
                        command.Parameters.Add("@confidence", SqlDbType.Float).Value = result.Confidence
                        command.Parameters.Add("@review", SqlDbType.Bit).Value = result.NeedsReview
                        command.Parameters.Add("@id", SqlDbType.Int).Value = result.Id
                        changed += Await command.ExecuteNonQueryAsync()
                    End Using
                Next
                Await transaction.CommitAsync()
            End Using
        End Using
        Return changed
    End Function
End Class
