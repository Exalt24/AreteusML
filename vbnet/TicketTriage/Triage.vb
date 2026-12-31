Public Class Ticket
    Public Property Id As Integer
    Public Property Body As String
End Class

Public Class TicketResult
    Public Property Id As Integer
    Public Property Intent As String
    Public Property Confidence As Double
    Public Property NeedsReview As Boolean
End Class

Public Interface ITicketStore
    ''' <summary>Tickets with no intent yet, oldest first, ids above <paramref name="afterId"/>.</summary>
    Function PendingAsync(afterId As Integer, count As Integer) As Task(Of List(Of Ticket))
    Function SaveAsync(results As IReadOnlyList(Of TicketResult)) As Task(Of Integer)
End Interface

Public Module Triage
    ''' <summary>The service refuses a longer message, so it is cut here.</summary>
    Public Const MaxLength As Integer = 10000

    Public Async Function RunAsync(store As ITicketStore, classifier As Classifier, Optional batch As Integer = Classifier.BatchLimit) As Task(Of Integer)
        Dim saved = 0
        Dim after = 0
        Do
            Dim tickets = Await store.PendingAsync(after, batch)
            If tickets.Count = 0 Then Return saved
            after = tickets(tickets.Count - 1).Id

            ' A blank ticket would make the service refuse the whole batch: send it to a person instead.
            Dim results = tickets.Where(Function(t) String.IsNullOrWhiteSpace(t.Body)).
                Select(Function(t) New TicketResult With {.Id = t.Id, .Intent = "none", .Confidence = 0, .NeedsReview = True}).ToList()
            Dim readable = tickets.Where(Function(t) Not String.IsNullOrWhiteSpace(t.Body)).ToList()
            Dim texts = readable.Select(Function(t) If(t.Body.Length > MaxLength, t.Body.Substring(0, MaxLength), t.Body)).ToList()
            Dim answers = Await classifier.ClassifyAsync(texts)
            For i = 0 To readable.Count - 1
                results.Add(New TicketResult With {.Id = readable(i).Id, .Intent = answers(i).Intent,
                    .Confidence = answers(i).Confidence, .NeedsReview = answers(i).NeedsReview})
            Next
            saved += Await store.SaveAsync(results)
        Loop
    End Function
End Module
