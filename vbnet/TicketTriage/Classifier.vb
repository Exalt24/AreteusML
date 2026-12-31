Imports System.Net
Imports System.Net.Http
Imports System.Net.Http.Json
Imports System.Text.Json.Serialization
Imports System.Threading

''' <summary>One answer from the model service.</summary>
Public Class Prediction
    <JsonPropertyName("label_name")> Public Property Intent As String
    <JsonPropertyName("confidence")> Public Property Confidence As Double
    <JsonPropertyName("low_confidence")> Public Property NeedsReview As Boolean
End Class

Public Class BatchReply
    <JsonPropertyName("predictions")> Public Property Predictions As List(Of Prediction)
End Class

''' <summary>Calls POST /predict/batch, waiting and trying again when the service is busy or restarting.</summary>
Public Class Classifier
    Public Const BatchLimit As Integer = 100

    Private ReadOnly _http As HttpClient
    Private ReadOnly _wait As Func(Of TimeSpan, Task)
    Private ReadOnly _attempts As Integer

    Public Sub New(http As HttpClient, Optional wait As Func(Of TimeSpan, Task) = Nothing, Optional attempts As Integer = 4)
        _http = http
        _wait = If(wait, New Func(Of TimeSpan, Task)(Function(span) Task.Delay(span)))
        _attempts = attempts
    End Sub

    Public Async Function ClassifyAsync(texts As IReadOnlyList(Of String), Optional cancel As CancellationToken = Nothing) As Task(Of List(Of Prediction))
        If texts.Count = 0 Then Return New List(Of Prediction)()
        If texts.Count > BatchLimit Then Throw New ArgumentException($"at most {BatchLimit} texts in one call")

        Dim attempt = 1
        Do
            Dim delay As TimeSpan
            Using response = Await _http.PostAsJsonAsync("predict/batch", New With {.texts = texts}, cancel)
                Dim busy = response.StatusCode = HttpStatusCode.TooManyRequests OrElse CInt(response.StatusCode) >= 500
                If Not busy OrElse attempt >= _attempts Then
                    response.EnsureSuccessStatusCode()
                    Dim reply = Await response.Content.ReadFromJsonAsync(Of BatchReply)(cancellationToken:=cancel)
                    ' A short reply would shift every later answer onto the wrong ticket.
                    If reply?.Predictions Is Nothing OrElse reply.Predictions.Count <> texts.Count Then
                        Throw New InvalidOperationException("the service returned a different number of answers than texts sent")
                    End If
                    Return reply.Predictions
                End If
                delay = If(response.Headers.RetryAfter?.Delta, TimeSpan.FromSeconds(Math.Pow(2, attempt - 1)))
            End Using
            Await _wait(delay)
            attempt += 1
        Loop
    End Function
End Class
