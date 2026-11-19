#    (C) Copyright 2026 Marco Bauer
#
#    This file is part of QodeApplications.
#
#    QodeApplications is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    QodeApplications is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with QodeApplications.  If not, see <http://www.gnu.org/licenses/>.
#



class DensBackend:
    def __init__(self, backend):
        self.backend = backend

    def init_backend(self, frags):
        if self.backend == "hummr":
            from hummr_dens.pybind_interface import HummrXREngine

            self.engine = HummrXREngine()
            #engine.configure()

            # frags should be [frag_name, input_file, roots, xr_level] or
            # [frag_name, input_file, roots, xr_level, selected CFGs {chg: {mult: CFGs}}] (selected CI spaces) or
            # [..., selected CFGs or None, extra_sectors]: extra_sectors(fragment engine) -> {chg: [mult]} sectors
            # hummr has to be initialized with in addition (e.g. for splitting the states, strong_split.py)
            return [self.add_fragment(frag) for frag in frags]

    def add_fragment(self, frag):
        """
        initializes one more fragment frag (see init_backend; e.g. after the state optimization, a fragment of the same
        molecule in other CI spaces) and returns [mo_coeffs, states]
        """
        if self.backend == "hummr":
            frag_engine = self.engine.add_fragment(
                frag[0],
                xr_level=frag[3],
            )

            """
            input_file = be.prepare_input(
                scratch_dir="scratch",
                filename="Be.inp",

                calc_type="CASSCF",
                charge=0,
                multiplicities=[1, 3],

                orb_guess="/home/marco/hummr_tests/Be_mos.C0",

                ints="RI",
                basis="6-31G",
                aux_basis="def2-JK",

                n_electrons=4,
                n_orbitals=9,
                nroots=[4, 2],

                ci_solver="FCI",
                max_iter=0,
                orb_step="SuperCIPTDIIS",
                switch_orb_step="DIIS",

                geometry=["Be 0 0 0"],
            )
            """

            mo_coeffs = frag_engine.initialize(frag[1])
            if len(frag) > 4 and frag[4] is not None:
                frag_engine.set_selected_cfgs(frag[4])

            # The extra (intermediate) sectors are only needed by hummr itself (their CSF spaces), they are
            # dropped from the returned states, i.e. they enter neither the densities nor the XR basis.
            roots = frag[2]
            requested = frag_engine.with_intermediate_sectors(roots)
            if len(frag) > 5 and frag[5] is not None:
                requested = {chg: dict(by_mult) for chg, by_mult in requested.items()}
                for chg, mults in frag[5](frag_engine).items():
                    for mult in mults:
                        requested.setdefault(chg, {}).setdefault(mult, 1)
                # (the intermediate sectors of the extra charges as well: the densities between the weak parts, e.g.
                #  ccaa within the charge +3 weak parts of Cu2+ states, resolve the identity over all multiplicities of
                #  those charges)
                requested = frag_engine.with_intermediate_sectors(requested)
            states = frag_engine.get_states(requested)
            states = {chg: {mult: vecs for mult, vecs in by_mult.items() if mult in roots.get(chg, {})}
                      for chg, by_mult in states.items() if chg in roots}

            return [mo_coeffs, states]
        raise NotImplementedError

    def build_densities(
            self,
            #frag_ind,
            #dens_builder_stuff,
            frag_name,
            xr_level,
            bra_states,
            ket_states,
            #n_threads,
            streamed=False,
            memory_budget=None,
            max_ops=-1,
            ):
        """
        Build all fragment density tensors required by get_xr_H.
        streamed: the contractions of the large types are evaluated on demand (hummr_dens/streamed.py), keeping
                  at most memory_budget bytes of their densities
        max_ops:  only the types with at most this many operators (-1: all types of xr_level)

        state_coeffs[chg] has shape
            (n_states, n_csf)

        Returns the density object expected by get_xr_H.
        """
        if self.backend == "in_house":
            pass
            #from densities import build_tensors  # from Be-states (set PYTHONPATH for this to work)
            #return build_tensors(*dens_builder_stuff[frag_ind][:-1],
            #                      options=dens_builder_stuff[frag_ind][-1],
            #                      n_threads=n_threads)
        elif self.backend == "hummr":
            # only pybind11 interface available here, but if you need it, there is an additional
            # JSON import in the hummr directory, as well as in the Be-states.dens_from_hummr.py
            return self.engine.fragments[frag_name].compute_densities(
                            bra=bra_states,
                            ket=ket_states,
                            xr_level=xr_level,
                            streamed=streamed,
                            memory_budget=memory_budget,
                            max_ops=max_ops,
                        )
        else:
            raise NotImplementedError

    def frozen_core(self, frag_name):
        """
        Indices of the frozen (doubly occupied) core MOs of a fragment, as needed for
        basis.core of the core projection in get_ints.  The densities returned by
        build_densities already include the core (see embed_frozen_core).
        """
        if self.backend == "hummr":
            return list(range(self.engine.fragments[frag_name].n_core))
        return []

    def csf_layout(self, frag_name):
        """{charge: {mult: [(cfg, first CSF position, number of CSFs)]}} of the sectors of a fragment"""
        if self.backend == "hummr":
            return self.engine.fragments[frag_name].csf_layout()
        raise NotImplementedError

    def finalize_all(self):
        if self.backend == "hummr":
            for hummr_instance in self.engine.fragments.values():
                hummr_instance.finalize()
        else:
            pass
