import SwiftUI

/// The only screen. STOP sits in the top right corner, where neither the keyboard nor a question
/// can cover it.
struct FlightView: View {
    @ObservedObject var pilot: Pilot
    @ObservedObject var pairing: Pairing
    @AppStorage(MacAddress.storeKey) private var address = ""

    private var screen: Screen { pilot.screen }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if let picture = pilot.aircraft.picture {
                Picture(view: picture).ignoresSafeArea()
            }
            HStack(alignment: .top, spacing: 24) {
                VStack(alignment: .leading, spacing: 12) {
                    lines
                    messages
                    if screen.paired && !screen.macIsConnected && !screen.armed { addressField }
                    Spacer(minLength: 0)
                    if pilot.asksAboutPropellers { propellerQuestion }
                    if pairing.asks { pairingQuestion }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                buttons
            }
            .padding()
        }
        .ignoresSafeArea(.keyboard)
        .preferredColorScheme(.dark)
        .statusBarHidden()
        .persistentSystemOverlays(.hidden)
    }

    private var lines: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(screen.drone)
            Text(screen.mac)
            Text(screen.battery)
            if let position = screen.position { Text(position).foregroundColor(.yellow) }
        }
        .font(.headline)
        .modifier(OnVideo())
    }

    @ViewBuilder private var messages: some View {
        if let seconds = screen.countdown {
            Text("The motors start in \(seconds)")
                .font(.system(size: 40, weight: .heavy))
                .foregroundColor(.red)
                .modifier(OnVideo())
        }
        if let reason = screen.letGo {
            Text("The app let go. \(reason). You fly.")
                .font(.headline)
                .foregroundColor(.orange)
                .modifier(OnVideo())
        }
        if let notice = screen.notice {
            Text(notice).foregroundColor(.orange).modifier(OnVideo())
        }
        if screen.offer == .signalLost { byHand(.signalLost) }
        if let notice = pairing.notice {
            Text(notice).foregroundColor(.orange).modifier(OnVideo())
        }
        if !screen.paired {
            Text("On the Mac run brickgauge pair, then point the iPhone's camera at the code.")
                .font(.headline)
                .modifier(OnVideo())
        }
        if !screen.missing.isEmpty {
            VStack(alignment: .leading, spacing: 2) {
                Text("Before you can start:")
                ForEach(screen.missing, id: \.self) { Text($0) }
            }
            .foregroundColor(.yellow)
            .modifier(OnVideo())
        }
        if screen.offer == .restart { byHand(.restart) }
    }

    private func byHand(_ what: ByHand) -> some View {
        HoldButton(title: what.words, ready: true, began: { pilot.byHandBegan(what) }, ended: pilot.byHandEnded)
            .frame(maxWidth: 340)
    }

    private var addressField: some View {
        HStack {
            TextField("Address of the Mac, empty to look for it", text: $address)
                .textFieldStyle(.roundedBorder)
                .keyboardType(.URL)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .frame(maxWidth: 340)
                .onSubmit(connect)
            Button("Connect", action: connect)
                .buttonStyle(.bordered)
                .disabled(!typed.isEmpty && MacAddress(typed) == nil)
        }
    }

    private var propellerQuestion: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("The Mac wants to rehearse. The motors will turn. Are all propellers off the drone?")
                .font(.headline)
            HStack {
                Button("The propellers are off") { pilot.propellersAreOff(true) }
                    .buttonStyle(.borderedProminent)
                Button("Do not rehearse", role: .cancel) { pilot.propellersAreOff(false) }
                    .buttonStyle(.bordered)
            }
        }
        .modifier(OnVideo())
    }

    private var pairingQuestion: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Pair with the Mac that shows this code? It will be able to steer the drone.")
                .font(.headline)
            HStack {
                Button("Pair") { pairing.answer(true) }.buttonStyle(.borderedProminent)
                Button("Do not pair", role: .cancel) { pairing.answer(false) }.buttonStyle(.bordered)
            }
        }
        .modifier(OnVideo())
    }

    private var buttons: some View {
        VStack(spacing: 16) {
            StopButton(action: pilot.stop)
            Spacer(minLength: 0)
            if screen.armed {
                Button(action: pilot.land) {
                    Text(screen.landing ? "Landing" : "Land")
                        .font(.title2.bold())
                        .frame(maxWidth: .infinity, minHeight: 64)
                }
                .buttonStyle(.bordered)
                .tint(.white)
                .disabled(!screen.flying || screen.landing)
            } else {
                HoldButton(
                    title: "Hold to start", ready: screen.missing.isEmpty, began: pilot.holdBegan,
                    ended: pilot.holdEnded)
            }
        }
        .frame(width: 210)
    }

    private var typed: String { address.trimmingCharacters(in: .whitespaces) }

    private func connect() {
        pilot.useMac(at: MacAddress(typed))
    }
}

/// Works when the finger comes down, not when it leaves as a normal button does.
private struct StopButton: View {
    let action: () -> Void
    @GestureState private var held = false

    var body: some View {
        Text("STOP")
            .font(.system(size: 40, weight: .heavy))
            .frame(maxWidth: .infinity, minHeight: 130)
            .background(held ? Color(red: 0.6, green: 0, blue: 0) : Color.red)
            .foregroundColor(.white)
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .gesture(DragGesture(minimumDistance: 0).updating($held) { _, held, _ in held = true })
            .onChange(of: held) { if $0 { action() } }
            .accessibilityAddTraits(.isButton)
            .accessibilityAction(.default, action)
    }
}

/// `Guard` measures the second; the button only says when the finger comes and goes.
private struct HoldButton: View {
    let title: String
    let ready: Bool
    let began: () -> Void
    let ended: () -> Void
    @GestureState private var held = false

    var body: some View {
        Text(held ? "Keep holding" : title)
            .font(.title2.bold())
            .frame(maxWidth: .infinity, minHeight: 64)
            .background(ready ? (held ? Color.green : Color.blue) : Color.gray)
            .foregroundColor(.white)
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .gesture(DragGesture(minimumDistance: 0).updating($held) { _, held, _ in held = true })
            .onChange(of: held) { $0 ? began() : ended() }
            .onDisappear(perform: ended)
    }
}

/// Keeps text readable over the live video.
private struct OnVideo: ViewModifier {
    func body(content: Content) -> some View {
        content
            .padding(8)
            .background(Color.black.opacity(0.6))
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .foregroundColor(.white)
    }
}

private struct Picture: UIViewRepresentable {
    let view: UIView

    func makeUIView(context: Context) -> UIView { view }
    func updateUIView(_ uiView: UIView, context: Context) {}
}
