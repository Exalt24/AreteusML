Imports System.Net
Imports System.Net.Http
Imports System.Text
Imports System.Text.Json
Imports System.Threading
Imports Xunit

''' <summary>Stands in for the model service: answers each text with "intent:" plus the text.</summary>
Public Class FakeService
    Inherits HttpMessageHandler

    Public ReadOnly Statuses As New Queue(Of HttpStatusCode)()
    Public Calls As Integer
    Public DropOne As Boolean

    Protected Overrides Async Function SendAsync(request As HttpRequestMessage, cancel As CancellationToken) As Task(Of HttpResponseMessage)
        Calls += 1
        Dim status = If(Statuses.Count > 0, Statuses.Dequeue(), HttpStatusCode.OK)
        If status <> HttpStatusCode.OK Then Return New HttpResponseMessage(status)
        Using document = JsonDocument.Parse(Await request.Content.ReadAsStringAsync(cancel))
            Dim answers = document.RootElement.GetProperty("texts").EnumerateArray().
                Select(Function(t) New With {.label_name = "intent:" & t.GetString(), .confidence = 0.9, .low_confidence = False}).ToList()
            If DropOne Then answers.RemoveAt(0)
            Return New HttpResponseMessage(HttpStatusCode.OK) With {
                .Content = New StringContent(JsonSerializer.Serialize(New With {.predictions = answers}), Encoding.UTF8, "application/json")}
        End Using
    End Function
End Class

Public Class MemoryStore
    Implements ITicketStore

    Public ReadOnly Tickets As New List(Of Ticket)()
    Public ReadOnly Saved As New Dictionary(Of Integer, TicketResult)()

    Public Function PendingAsync(afterId As Integer, count As Integer) As Task(Of List(Of Ticket)) Implements ITicketStore.PendingAsync
        Return Task.FromResult(Tickets.Where(Function(t) t.Id > afterId AndAlso Not Saved.ContainsKey(t.Id)).OrderBy(Function(t) t.Id).Take(count).ToList())
    End Function

    Public Function SaveAsync(results As IReadOnlyList(Of TicketResult)) As Task(Of Integer) Implements ITicketStore.SaveAsync
        For Each result In results
            Saved.Add(result.Id, result)
        Next
        Return Task.FromResult(results.Count)
    End Function
End Class

Public Class TriageTests
    Private Shared Function Client(service As FakeService, Optional waits As List(Of TimeSpan) = Nothing) As Classifier
        Dim http = New HttpClient(service) With {.BaseAddress = New Uri("http://model.test/")}
        Return New Classifier(http, Function(span)
                                        waits?.Add(span)
                                        Return Task.CompletedTask
                                    End Function)
    End Function

    <Fact>
    Public Async Function EveryTicketGetsItsOwnAnswerAcrossBatches() As Task
        Dim store As New MemoryStore()
        For i = 1 To 25
            store.Tickets.Add(New Ticket With {.Id = i, .Body = If(i Mod 7 = 0, "  ", $"message {i}")})
        Next
        Dim saved = Await Triage.RunAsync(store, Client(New FakeService()), batch:=10)
        Assert.Equal(25, saved)
        For Each ticket In store.Tickets
            Dim result = store.Saved(ticket.Id)
            If String.IsNullOrWhiteSpace(ticket.Body) Then
                Assert.Equal("none", result.Intent)
                Assert.True(result.NeedsReview)
            Else
                Assert.Equal("intent:" & ticket.Body, result.Intent)
            End If
        Next
    End Function

    <Fact>
    Public Async Function ABusyServiceIsTriedAgain() As Task
        Dim service As New FakeService()
        service.Statuses.Enqueue(HttpStatusCode.TooManyRequests)
        service.Statuses.Enqueue(HttpStatusCode.ServiceUnavailable)
        Dim waits As New List(Of TimeSpan)()
        Dim answers = Await Client(service, waits).ClassifyAsync({"a"})
        Assert.Equal("intent:a", answers(0).Intent)
        Assert.Equal(3, service.Calls)
        Assert.Equal({TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(2)}, waits)
    End Function

    <Fact>
    Public Async Function ItGivesUpAndSavesNothingWhenTheServiceStaysDown() As Task
        Dim service As New FakeService()
        For i = 1 To 4
            service.Statuses.Enqueue(HttpStatusCode.InternalServerError)
        Next
        Dim store As New MemoryStore()
        store.Tickets.Add(New Ticket With {.Id = 1, .Body = "a"})
        Await Assert.ThrowsAsync(Of HttpRequestException)(Function() Triage.RunAsync(store, Client(service)))
        Assert.Empty(store.Saved)
    End Function

    <Fact>
    Public Async Function AShortReplyIsRefused() As Task
        Dim service As New FakeService With {.DropOne = True}
        Await Assert.ThrowsAsync(Of InvalidOperationException)(Function() Client(service).ClassifyAsync({"a", "b"}))
    End Function

    <Fact>
    Public Async Function ABadRequestIsNotRetried() As Task
        Dim service As New FakeService()
        service.Statuses.Enqueue(HttpStatusCode.UnprocessableEntity)
        Await Assert.ThrowsAsync(Of HttpRequestException)(Function() Client(service).ClassifyAsync({"a"}))
        Assert.Equal(1, service.Calls)
    End Function
End Class
